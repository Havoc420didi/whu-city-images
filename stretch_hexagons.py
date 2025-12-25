#!/usr/bin/env python3
"""
Script to stretch hexagon images in the road directory to match the reference image dimensions.
"""

from PIL import Image
import os

# Configuration
ROAD_DIR = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/road'
OUTPUT_DIR = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/road_stretched'
REFERENCE_IMAGE = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/part-1/plant-1.jpg'

# Hexagon stretching parameters (adjust based on reference image analysis)
# Typical hexagon aspect ratio is approximately 1.1547 (width/height for regular hexagon)
# If reference shows stretched hexagons, adjust the target ratio
TARGET_ASPECT_RATIO = 1.2  # Adjust this value based on your analysis
TARGET_SIZE = (512, 400)  # Final size for all processed images

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def analyze_reference_image():
    """Analyze the reference image to get hexagon dimensions."""
    try:
        with Image.open(REFERENCE_IMAGE) as img:
            print(f"Reference image dimensions: {img.size}")
            print(f"Reference image format: {img.format}")
            print(f"Reference image mode: {img.mode}")
            return img.size
    except Exception as e:
        print(f"Error analyzing reference image: {e}")
        return None

def stretch_hexagon(image_path, output_path, target_ratio, target_size):
    """Stretch a hexagon image to the target aspect ratio and final size."""
    try:
        with Image.open(image_path) as img:
            original_width, original_height = img.size
            print(f"Original: {os.path.basename(image_path)} - {original_width}x{original_height}")
            
            # First, stretch to the target aspect ratio
            current_ratio = original_width / original_height
            
            if current_ratio < target_ratio:
                # Stretch horizontally
                stretched_width = int(original_height * target_ratio)
                stretched_height = original_height
            else:
                # Stretch vertically
                stretched_height = int(original_width / target_ratio)
                stretched_width = original_width
            
            # Apply the stretch transformation
            stretched_img = img.resize((stretched_width, stretched_height), Image.LANCZOS)
            
            # Then resize to the final target size (512x512)
            final_img = stretched_img.resize(target_size, Image.LANCZOS)
            
            # Save the result
            final_img.save(output_path, 'PNG')
            print(f"Final: {os.path.basename(output_path)} - {target_size[0]}x{target_size[1]}")
            
            return True
    except Exception as e:
        print(f"Error stretching {os.path.basename(image_path)}: {e}")
        return False

def main():
    """Main function to process all hexagon images."""
    print("Starting hexagon stretching process...")
    print(f"Reference image: {REFERENCE_IMAGE}")
    print(f"Road images directory: {ROAD_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Target aspect ratio: {TARGET_ASPECT_RATIO}")
    
    # Analyze reference image
    reference_size = analyze_reference_image()
    
    # Get all image files in the road directory
    image_files = [
        f for f in os.listdir(ROAD_DIR) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]
    
    print(f"\nFound {len(image_files)} images to process:")
    
    # Process each image
    success_count = 0
    for file_name in image_files:
        input_path = os.path.join(ROAD_DIR, file_name)
        output_path = os.path.join(OUTPUT_DIR, file_name)
        
        if stretch_hexagon(input_path, output_path, TARGET_ASPECT_RATIO, TARGET_SIZE):
            success_count += 1
    
    print(f"\nProcessing complete: {success_count}/{len(image_files)} images successfully stretched")
    print(f"Stretched images saved to: {OUTPUT_DIR}")
    
    # Provide instructions for manual adjustment
    print("\nNote: You may need to adjust the TARGET_ASPECT_RATIO in this script")
    print("based on visual comparison with the reference image.")

if __name__ == "__main__":
    main()
