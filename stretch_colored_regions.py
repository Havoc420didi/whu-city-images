#!/usr/bin/env python3
"""
Script to stretch colored regions in hexagon images based on horizontal center line.
"""

from PIL import Image
import os
import numpy as np

# Configuration
INPUT_DIR = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/road_stretched'
OUTPUT_DIR = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/road_stretched_final'
VERTICAL_STRETCH_RATIO = 1.2  # Ratio to stretch colored regions vertically (1.0 = no stretch)
COLOR_THRESHOLD = 0.1  # Threshold for identifying colored pixels (0.0 to 1.0)

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def identify_colored_regions(image):
    """Identify colored regions in the image."""
    # Convert image to numpy array
    img_array = np.array(image)
    
    # Get image dimensions
    height, width, channels = img_array.shape
    
    # Identify colored pixels (non-transparent and not very dark)
    if channels == 4:  # RGBA
        alpha_mask = img_array[:, :, 3] > 128  # Opaque pixels
        # Calculate brightness for RGB channels
        brightness = np.mean(img_array[:, :, :3], axis=2) / 255.0
        colored_mask = alpha_mask & (brightness > COLOR_THRESHOLD)
    else:  # RGB
        brightness = np.mean(img_array[:, :, :3], axis=2) / 255.0
        colored_mask = brightness > COLOR_THRESHOLD
    
    return colored_mask

def stretch_colored_regions(image_path, output_path, stretch_ratio):
    """Stretch colored regions based on horizontal center line."""
    try:
        with Image.open(image_path) as img:
            original_width, original_height = img.size
            print(f"Processing: {os.path.basename(image_path)} - {original_width}x{original_height}")
            
            # Convert to RGBA to handle transparency
            img_rgba = img.convert('RGBA')
            img_array = np.array(img_rgba)
            
            # Identify colored regions
            colored_mask = identify_colored_regions(img_rgba)
            
            # Find vertical range of colored regions
            colored_rows = np.where(np.any(colored_mask, axis=1))[0]
            if len(colored_rows) == 0:
                print(f"  No colored regions found, skipping.")
                return True
            
            # Calculate horizontal center line based on colored regions
            min_row = colored_rows.min()
            max_row = colored_rows.max()
            center_row = int((min_row + max_row) / 2)
            
            print(f"  Colored region: rows {min_row}-{max_row}, center at row {center_row}")
            
            # Create output array as copy of original image to preserve all boundaries
            output_array = np.copy(img_array)
            
            # Calculate how much we can stretch without going out of bounds
            # Maximum allowed stretch based on image boundaries
            max_allowed_stretch_up = center_row
            max_allowed_stretch_down = original_height - 1 - center_row
            
            # Calculate actual stretch distances while respecting boundaries
            original_height_half = (max_row - min_row) / 2
            stretch_up = min(int(original_height_half * stretch_ratio), max_allowed_stretch_up)
            stretch_down = min(int(original_height_half * stretch_ratio), max_allowed_stretch_down)
            
            # New vertical range for stretched colored region
            new_min_row = center_row - stretch_up
            new_max_row = center_row + stretch_down
            
            print(f"  Stretched colored region: rows {new_min_row}-{new_max_row}")
            
            # Stretch the colored region while preserving smooth transitions
            for new_y in range(new_min_row, new_max_row + 1):
                # Calculate relative position within the stretched region
                if stretch_up + stretch_down > 0:
                    relative_pos = (new_y - new_min_row) / (stretch_up + stretch_down)
                    # Map back to original colored region position
                    original_colored_y = min_row + int(relative_pos * (max_row - min_row))
                    
                    # Ensure we stay within original colored region bounds
                    original_colored_y = max(min_row, min(max_row, original_colored_y))
                    
                    # Copy the row from original colored region to new position
                    output_array[new_y, :] = img_array[original_colored_y, :]
            
            # Convert back to image
            output_img = Image.fromarray(output_array, 'RGBA')
            
            # Save the result
            output_img.save(output_path, 'PNG')
            print(f"  Saved: {os.path.basename(output_path)} - {original_width}x{original_height}")
            
            return True
    except Exception as e:
        print(f"Error processing {os.path.basename(image_path)}: {e}")
        return False

def main():
    """Main function to process all images."""
    print("Starting colored regions stretching process...")
    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Vertical stretch ratio: {VERTICAL_STRETCH_RATIO}")
    
    # Get all image files in the input directory
    image_files = [
        f for f in os.listdir(INPUT_DIR) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]
    
    print(f"\nFound {len(image_files)} images to process:")
    
    # Process each image
    success_count = 0
    for file_name in image_files:
        input_path = os.path.join(INPUT_DIR, file_name)
        output_path = os.path.join(OUTPUT_DIR, file_name)
        
        if stretch_colored_regions(input_path, output_path, VERTICAL_STRETCH_RATIO):
            success_count += 1
    
    print(f"\nProcessing complete: {success_count}/{len(image_files)} images successfully processed")
    print(f"Processed images saved to: {OUTPUT_DIR}")
    
    print("\nNote: You can adjust the VERTICAL_STRETCH_RATIO in this script")
    print("to control how much the colored regions are stretched vertically.")

if __name__ == "__main__":
    main()
