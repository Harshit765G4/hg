from PIL import Image, ImageDraw

img = Image.new("RGB", (640, 480), color=(235, 238, 242))
draw = ImageDraw.Draw(img)

# Simulated "table" surface and two distinct blocks for a quick I/O check
draw.rectangle([40, 320, 600, 440], fill=(160, 120, 85), outline=(90, 60, 35), width=4)
draw.rectangle([110, 190, 290, 320], fill=(70, 130, 180), outline=(30, 60, 100), width=4)
draw.ellipse([370, 220, 490, 320], fill=(220, 90, 70), outline=(120, 30, 20), width=4)

img.save("simple.jpg", quality=92)
print("Saved simple.jpg")