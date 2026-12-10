from django.db import models

# -------------------- Rose Images --------------------
class RoseImage(models.Model):
    image = models.ImageField(upload_to='rose_uploads/')
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f'Rose image uploaded on {self.uploaded_at}'


# -------------------- Banana Images --------------------
class BananaImage(models.Model):
    image = models.ImageField(upload_to='banana_uploads/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    is_banana = models.BooleanField(default=False)
    disease_label = models.CharField(max_length=255, null=True, blank=True)
    disease_confidence = models.FloatField(null=True, blank=True)
    remedy = models.JSONField(null=True, blank=True)

    def __str__(self):
        return f'Banana image uploaded on {self.uploaded_at}'
