from mongoengine import Document, StringField
from django.contrib.auth.hashers import make_password, check_password

# -------------------- MongoDB User --------------------
class CustomUser(Document):
    username = StringField(required=True, unique=True)
    email = StringField(required=True, unique=True)
    password = StringField(required=True)

    def set_password(self, password):
        self.password = make_password(password)
        self.save()

    def check_password(self, password):
        return check_password(password, self.password)


# -------------------- Rose Folder --------------------
class RoseFolder(Document):
    name = StringField(required=True)
    path = StringField(required=True)
    category = StringField(
        choices=[
            ('Rose', 'Rose'),
            ('NotRose', 'Not Rose'),
            ('Healthy', 'Healthy Leaf'),
            ('BlackSpot', 'Black Spot'),
            ('Mildew', 'Downy Mildew'),
        ],
        required=True
    )

    def __str__(self):
        return self.name


# -------------------- Banana Folder --------------------
class BananaFolder(Document):
    name = StringField(required=True)
    path = StringField(required=True)
    category = StringField(
        choices=[
            ('Banana', 'Banana'),
            ('NotBanana', 'Not Banana'),
            ('Healthy', 'Healthy Leaf'),
            ('BlackSigatoka', 'Black Sigatoka'),
            ('InsectPest', 'Insect Pest'),
            ('Moko', 'Moko'),
            ('PanamaDisease', 'Panama Disease'),
        ],
        required=True
    )

    def __str__(self):
        return self.name
