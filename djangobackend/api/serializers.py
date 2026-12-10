from rest_framework import serializers
from .models import RoseImage, BananaImage         # Django ORM
from .mongo_models import CustomUser              # MongoEngine
from mongoengine.errors import ValidationError, NotUniqueError

# -------------------- Signup Serializer --------------------
class RegisterSerializer(serializers.Serializer):
    username = serializers.CharField(required=True)
    email = serializers.EmailField(required=True)
    password = serializers.CharField(write_only=True, required=True)

    def validate_username(self, value):
        return value.strip().replace('\n', '')

    def validate_email(self, value):
        return value.strip().replace('\n', '')

    def create(self, validated_data):
        try:
            user = CustomUser(
                username=validated_data['username'],
                email=validated_data['email'],
                password=validated_data['password']
            )
            user.set_password(validated_data['password'])
            user.save()
            return user
        except NotUniqueError:
            raise serializers.ValidationError("Username or email already exists.")
        except ValidationError as e:
            raise serializers.ValidationError(str(e))
        except Exception as e:
            raise serializers.ValidationError(f"An error occurred: {str(e)}")


# -------------------- Login Serializer --------------------
class LoginSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(write_only=True)

    def validate_email(self, value):
        return value.strip().replace('\n', '')

    def validate(self, data):
        email = data.get('email')
        password = data.get('password')

        try:
            user = CustomUser.objects.get(email=email)
            if not user.check_password(password):
                raise serializers.ValidationError("Invalid email or password.")
        except CustomUser.DoesNotExist:
            raise serializers.ValidationError("User not found with this email.")
        except Exception as e:
            raise serializers.ValidationError(f"An unexpected error occurred: {str(e)}")

        return {'user': user}


# -------------------- Rose Image Serializer --------------------
class RoseImageSerializer(serializers.ModelSerializer):
    class Meta:
        model = RoseImage
        fields = ['id', 'image', 'uploaded_at']


# -------------------- Banana Image Serializer --------------------
class BananaImageSerializer(serializers.ModelSerializer):
    class Meta:
        model = BananaImage
        fields = [
            'id',
            'image',
            'uploaded_at',
            'is_banana',
            'disease_label',
            'disease_confidence',
            'remedy'
        ]
