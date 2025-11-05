from django.db import models
# home/models.py


class SkinTone(models.Model):
    hex_code = models.CharField(max_length=10)  # For hex codes, e.g., "#FFFFFF"
    rgb_value = models.CharField(max_length=10)  # To store RGB, e.g., "255, 255, 255"

    def __str__(self):
        return f"{self.hex_code} - {self.rgb_value}"

# Create your models here.
