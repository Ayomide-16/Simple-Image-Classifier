from PIL import Image
import os


def resize_images_in_dataset(main_dir, target_size):
    """
    Resize all images in the dataset (including train, test, validate folders)
    to the exact target size, saving them in their original folders.

    Parameters:
    - main_dir: str, path to the main dataset directory.
    - target_size: tuple, desired image size (width, height), e.g., (224, 224).
    """
    # Walk through all subdirectories and files in main_dir
    for subdir, _, files in os.walk(main_dir):
        for file in files:
            # Process only image files based on file extension
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                file_path = os.path.join(subdir, file)
                try:
                    with Image.open(file_path) as img:
                        # Resize the image exactly to the target size using LANCZOS resampling
                        img = img.resize(target_size, Image.Resampling.LANCZOS)
                        # Save the resized image, overwriting the original file
                        img.save(file_path)
                        print(f"Resized and saved: {file_path}")
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")


if __name__ == '__main__':
    # Set your main dataset directory (the folder that contains train, test, validate)
    main_dataset_dir = r"C:\Users\Samuel Abolarinwa\Desktop\dataset"
    # Set the target size for training (commonly 224x224 pixels)
    desired_size = (224, 224)

    resize_images_in_dataset(main_dataset_dir, desired_size)