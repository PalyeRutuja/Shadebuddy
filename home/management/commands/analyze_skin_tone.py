from django.core.management.base import BaseCommand
from home.models import SkinTone
import cv2
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt

class Command(BaseCommand):
    help = 'Process an image to analyze skin tone'

    def add_arguments(self, parser):
        parser.add_argument('image_path', type=str)

    def handle(self, *args, **kwargs):
        image_path = kwargs['image_path']
        skin_tones = list(SkinTone.objects.values_list('r', 'g', 'b'))

        if not skin_tones:
            self.stdout.write("No skin tones found in the database.")
            return

        try:
            image = Image.open(image_path)
            image = image.convert('RGB')
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            most_used_color = self.get_most_used_color(image_cv)

            if self.is_skin_tone(most_used_color, skin_tones):
                self.stdout.write("It's a skin tone!")
                complementary_color = self.get_complementary(most_used_color)
                hsv = self.rgb_to_hsv(most_used_color)

                analogous_colors = self.get_analogous_colors(hsv)
                triadic_colors = self.get_triadic_colors(hsv)

                colors_to_display = [most_used_color, complementary_color] + analogous_colors + triadic_colors
                self.display_colors(colors_to_display)
            else:
                self.stdout.write("Not a skin tone.")

        except Exception as e:
            self.stdout.write(f"Error processing image: {e}")

    # (Add the rest of your methods here: get_most_used_color, is_skin_tone, etc.)

