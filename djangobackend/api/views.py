import os
import uuid
import random
import string
import json
from datetime import timedelta

import numpy as np
import cv2
from PIL import Image

from django.conf import settings
from django.core.mail import send_mail
from django.core.cache import cache
from django.core.files.storage import default_storage
from django.http import JsonResponse

from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework import status
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.authentication import JWTAuthentication

from mongoengine import connect, Document, StringField

# Serializers
from . import serializers
from .serializers import (
    LoginSerializer,
    RegisterSerializer,
    RoseImageSerializer,
    BananaImageSerializer
)

# Django ORM models (for ORM storage)
from .models import RoseImage, BananaImage  

# MongoEngine models (for users and folders)
from .mongo_models import CustomUser, RoseFolder, BananaFolder

# =======================
# TensorFlow / Keras Imports
# =======================
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobilenetv3_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# Remedy engine for rose disease treatment advice
from .rose_remedy_engine import best_remedy

# Import Banana remedy engine
from .banana_remedy_engine import best_remedy

# ✅ Django ORM models
from .models import RoseImage, BananaImage

# ✅ MongoEngine models
from .mongo_models import CustomUser, RoseFolder, BananaFolder

# ✅ ML models
from .rose_model import rose_model, disease_model, idx_to_class
from .banana_model import (
    banana_model,
    banana_disease_model,
    img_size_classifier,
    img_size_disease,
    disease_classes,
    threshold
)

# Import rose remedies & engine
from .rose_remedy_engine import best_remedy as rose_best_remedy
from .rose_remedy_knowledge import ROSE_REMEDIES

# Import banana remedies & engine
from .banana_remedy_engine import best_remedy as banana_best_remedy
from .banana_remedy_knowledge import BANANA_REMEDIES

# # Connect to MongoDB (adjust connection settings for production)
# connect('rosedata', host='mongodb+srv://ravipant1122:1122@cluster0.ef1rf.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0')

# Define User model using MongoEngine
class User(Document):
    username = StringField(required=True, unique=True)
    email = StringField(required=True, unique=True)
    password = StringField(required=True)

    def set_password(self, password):
        # Use bcrypt or another hashing method here in production
        self.password = password
        self.save()

    def check_password(self, password):
        # Add password check logic (e.g., bcrypt verification)
        return self.password == password



img_size = 224

def preprocess_image(image_path, img_size=224):
    from PIL import Image
    import numpy as np
    
    # Load image in RGB
    img = Image.open(image_path).convert("RGB")
    
    # Resize to model input
    img = img.resize((img_size, img_size))
    
    # Convert to numpy array
    img = np.array(img)
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    # Apply MobileNetV3 preprocessing
    img = mobilenetv3_preprocess(img)
    
    return img

# DRF login view with token generation using SimpleJWT
@api_view(['POST'])
@permission_classes([AllowAny])
def login_view(request):
    serializer = LoginSerializer(data=request.data)
    if serializer.is_valid():
        user = serializer.validated_data['user']
        # Generate JWT tokens
        refresh = RefreshToken.for_user(user)
        access_token = str(refresh.access_token)
        refresh_token = str(refresh)

        return Response({
            'message': 'Login successful!',
            'access': access_token,
            'refresh': refresh_token,
        }, status=status.HTTP_200_OK)

    return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

# DRF signup view with token generation using SimpleJWT
@api_view(['POST'])
@permission_classes([AllowAny])
def signup_view(request):
    serializer = RegisterSerializer(data=request.data)

    if serializer.is_valid():
        user = serializer.save()
        refresh = RefreshToken.for_user(user)
        access_token = str(refresh.access_token)
        return Response({
            'message': 'User registered successfully!',
            'token': access_token,
            'user_id': str(user.id),
            'email': user.email,
        }, status=status.HTTP_201_CREATED)
    else:
        print("Serializer errors:", serializer.errors)  # <-- Add this
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


# DRF Password Reset View using email instead of username
@api_view(['POST'])
def password_reset_view(request):
    data = request.data
    email = data.get('email')
    new_password = data.get('new_password')
    confirm_password = data.get('confirm_password')

    if not email or not new_password or not confirm_password:
        return Response({'error': 'Email, new password, and confirm password are required'}, status=status.HTTP_400_BAD_REQUEST)

    if new_password != confirm_password:
        return Response({'error': 'Passwords do not match'}, status=status.HTTP_400_BAD_REQUEST)

    # Check if the user exists
    user = User.objects.filter(email=email).first()
    if not user:
        return Response({'error': 'No user found with this email'}, status=status.HTTP_404_NOT_FOUND)

    # Reset the password
    user.set_password(new_password)
    return Response({'message': 'Password reset successful!'}, status=status.HTTP_200_OK)

# DRF logout view
@api_view(['POST'])
def logout_view(request):
    """Logout user and invalidate the JWT token."""
    try:
        refresh_token = request.data.get('refresh_token')
        if refresh_token:
            try:
                token = RefreshToken(refresh_token)
                token.blacklist()  # Invalidate the refresh token
                return Response({"message": "Logged out successfully"}, status=status.HTTP_200_OK)
            except TokenError as e:  # Use TokenError directly
                return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        return Response({"error": "No refresh token provided"}, status=status.HTTP_400_BAD_REQUEST)

    except Exception as e:
        return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
    
@api_view(['POST'])
@permission_classes([AllowAny])
def classify_rose_image(request):
    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image provided'}, status=400)

    image_file = request.FILES['image']

    # Save temporarily
    MEDIA_DIR = settings.MEDIA_ROOT
    if not os.path.exists(MEDIA_DIR):
        os.makedirs(MEDIA_DIR)
    image_path = os.path.join(MEDIA_DIR, image_file.name)
    with default_storage.open(image_path, 'wb+') as dest:
        for chunk in image_file.chunks():
            dest.write(chunk)

    try:
        # -------------------- Rose / Not-Rose --------------------
        img_rose = load_img(image_path, target_size=(img_size, img_size))
        img_rose = img_to_array(img_rose)
        img_rose = np.expand_dims(img_rose, axis=0)
        img_rose = mobilenetv3_preprocess(img_rose)

        rose_pred = rose_model.predict(img_rose, verbose=0)
        is_rose = rose_pred[0][0] > 0.5

        # -------------------- Disease Detection --------------------
        if is_rose:
            img_disease = load_img(image_path, target_size=(img_size, img_size))
            img_disease = img_to_array(img_disease)
            img_disease = np.expand_dims(img_disease, axis=0)
            img_disease = efficientnet_preprocess(img_disease)

            disease_pred = disease_model.predict(img_disease, verbose=0)
            class_idx = int(np.argmax(disease_pred, axis=-1))
            confidence = float(disease_pred[0][class_idx])
            disease_label = idx_to_class[class_idx]

            # Fetch remedy
            remedy = rose_best_remedy(disease_label, confidence)
        else:
            disease_label = "Not a Rose"
            confidence = None
            remedy = {"treatment": [], "prevention": []}

        # -------------------- Save to ORM --------------------
        rose_record = RoseImage.objects.create(image=image_file)
        serializer = RoseImageSerializer(rose_record)

        return JsonResponse({
            "rose_image": serializer.data,
            "is_rose": bool(is_rose),
            "disease_label": disease_label,
            "confidence": confidence,
            "remedy": remedy
        }, status=200)

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

@api_view(['POST'])
@permission_classes([AllowAny])
def classify_banana_image(request):
    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image provided'}, status=400)

    image_file = request.FILES['image']

    # Save temporarily
    MEDIA_DIR = settings.MEDIA_ROOT
    if not os.path.exists(MEDIA_DIR):
        os.makedirs(MEDIA_DIR)
    image_path = os.path.join(MEDIA_DIR, image_file.name)
    with default_storage.open(image_path, 'wb+') as dest:
        for chunk in image_file.chunks():
            dest.write(chunk)

    try:
        # -------------------- Banana / Not-Banana Classification --------------------
        img = Image.open(image_path).convert("RGB")
        img_classifier = img.resize((img_size_classifier, img_size_classifier))
        x = img_to_array(img_classifier)
        x = np.expand_dims(x, axis=0)
        x = mobilenetv3_preprocess(x)

        classifier_pred = banana_model.predict(x, verbose=0)[0][0]
        is_banana = classifier_pred >= 0.5
        classifier_confidence = float(classifier_pred if is_banana else 1 - classifier_pred)

        # -------------------- Disease Detection --------------------
        if is_banana:
            img_disease = img.resize((img_size_disease, img_size_disease))
            x_disease = img_to_array(img_disease)
            x_disease = np.expand_dims(x_disease, axis=0)
            x_disease = mobilenetv2_preprocess(x_disease)

            disease_pred = banana_disease_model.predict(x_disease, verbose=0)[0]
            class_idx = int(np.argmax(disease_pred))
            confidence = float(disease_pred[class_idx])
            disease_label = disease_classes[class_idx] if confidence >= threshold else "Disease not found, consult an expert"

            # Fetch remedy
            remedy = banana_best_remedy(disease_label, confidence) if disease_label != "Disease not found, consult an expert" else {"treatment": [], "prevention": []}
        else:
            disease_label = "Not a Banana"
            confidence = None
            remedy = {"treatment": [], "prevention": []}

        # -------------------- Save to ORM --------------------
        banana_record = BananaImage.objects.create(
            image=image_file,
            is_banana=is_banana,
            disease_label=disease_label,
            disease_confidence=confidence,
            remedy=remedy
        )
        serializer = BananaImageSerializer(banana_record)

        return JsonResponse({
            "banana_image": serializer.data,
            "is_banana": bool(is_banana),
            "classifier_confidence": classifier_confidence,
            "disease_label": disease_label,
            "disease_confidence": confidence,
            "remedy": remedy
        }, status=200)

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

# Manual signup view (non-DRF JSON handling)
def manual_signup_view(request):
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            username = data.get('username')
            email = data.get('email')
            password = data.get('password')

            # Check if user already exists
            if User.objects.filter(username=username).exists():
                return JsonResponse({"error": "Username already exists"}, status=400)
            if User.objects.filter(email=email).exists():
                return JsonResponse({"error": "Email already exists"}, status=400)

            # Create user
            user = User(username=username, email=email, password=password)
            user.set_password(password)
            user.save()

            # Create token
            refresh = RefreshToken.for_user(user)
            access_token = str(refresh.access_token)

            return JsonResponse({
                "message": "User registered successfully!",
                "token": access_token,
                "user_id": str(user.id),
                "email": user.email,
            }, status=201)
        except json.JSONDecodeError:
            return JsonResponse({"error": "Invalid JSON data"}, status=400)
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=400)

    return JsonResponse({"error": "Invalid method"}, status=405)


# Simple test views for direct responses (optional)
def signup(request):
    return JsonResponse({"message": "Signup successful!"})

def manual_signup(request):
    return JsonResponse({"message": "Manual Signup successful!"})

def login(request):
    return JsonResponse({"message": "Login successful!"})
