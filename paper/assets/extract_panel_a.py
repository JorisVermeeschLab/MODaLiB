import io
import os
import re
import sys

from PIL import Image, ImageDraw


# Panel A of Figure 1 (drawn with BioRender), extracted from the PDF file of the original figure

BOX = (53, 76, 843, 712)  # Left, top, right, bottom
OLD_LETTER = (15, 15, 75, 75)  # In the cropped image


# Find the 2048 x 1735 JPEG image in the PDF file
with open(sys.argv[1], 'rb') as f:
    pdf = f.read()
images = []
for match in re.finditer(rb'\xff\xd8\xff.*?\xff\xd9(?=\s*endstream)', pdf, flags=re.DOTALL):
    images.append(Image.open(io.BytesIO(match.group())))
image = next(im for im in images if im.size == (2048, 1735))

# Crop the panel and paint over the old panel letter
image = image.convert('RGB').crop(BOX)
ImageDraw.Draw(image).rectangle(OLD_LETTER, fill=image.getpixel((8, 8)))
image.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figure1-panel-a.png'))
