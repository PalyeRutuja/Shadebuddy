from django.core.management.base import BaseCommand
from PIL import Image
import cv2
import numpy as np
from home.views import extract_skin_region, get_dominant_color, calculate_color_palette

class Command(BaseCommand):
    help = "Analyze a skin tone from image via CLI"

    def add_arguments(self, parser):
        parser.add_argument("image_path", type=str)

    def handle(self, *args, **kwargs):
        image_path = kwargs['image_path']
        image = np.array(Image.open(image_path).convert('RGB'))
        image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        skin = extract_skin_region(image_cv)
        base_color = get_dominant_color(skin)
        palette = calculate_color_palette(base_color)

        self.stdout.write(f"Skin Tone: {base_color}")
        self.stdout.write(f"Recommended Colors: {palette}")
