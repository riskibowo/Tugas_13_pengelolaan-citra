import os
import argparse
import requests
import cv2
import numpy as np
import matplotlib.pyplot as plt

def calculate_mse(imageA, imageB):
    # the 'Mean Squared Error' between the two images is the
    # sum of the squared difference between the two images;
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err

def calculate_psnr(imageA, imageB):
    mse = calculate_mse(imageA, imageB)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def process_image(image_source, output_path='output.png'):
    # Check if it's a URL
    if image_source.startswith('http://') or image_source.startswith('https://'):
        print(f"Downloading image from {image_source}...")
        response = requests.get(image_source, stream=True)
        if response.status_code == 200:
            with open('temp_image.png', 'wb') as f:
                f.write(response.content)
            img_path = 'temp_image.png'
        else:
            print(f"Failed to download image from {image_source}")
            return
    else:
        img_path = image_source

    if not os.path.exists(img_path):
        print(f"Image not found: {img_path}")
        return

    # Load image
    print(f"Loading image {img_path}...")
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image from {img_path}")
        return

    # Convert to grayscale
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Calculate SVD
    print("Calculating SVD...")
    u, s, v = np.linalg.svd(gray_image, full_matrices=False)

    # Plotting
    comps = [len(s), 1, 5, 10, 15, 20]

    plt.figure(figsize=(15, 10))

    for i in range(len(comps)):
        num_components = min(comps[i], len(s))

        low_rank = u[:, :num_components] @ np.diag(s[:num_components]) @ v[:num_components, :]

        # Clip values to valid range for uint8 for metrics calculation
        low_rank_clipped = np.clip(low_rank, 0, 255).astype(np.uint8)

        mse = calculate_mse(gray_image, low_rank_clipped)
        psnr = calculate_psnr(gray_image, low_rank_clipped)

        plt.subplot(2, 3, i + 1)
        plt.imshow(low_rank, cmap='gray')

        if i == 0:
            title = f'Actual Image\nn_components = {num_components}\nMSE: {mse:.2f}, PSNR: {psnr:.2f} dB'
        else:
            title = f'n_components = {num_components}\nMSE: {mse:.2f}, PSNR: {psnr:.2f} dB'

        plt.title(title)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved plot to {output_path}")

    # Cleanup temp file
    if image_source.startswith('http://') or image_source.startswith('https://'):
        if os.path.exists('temp_image.png'):
            os.remove('temp_image.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="SVD Image Compression")
    # default to the URL from the README
    parser.add_argument("--image", type=str, default='https://get.pxhere.com/photo/grass-animal-pet-kitten-cat-feline-mammal-child-pets-animals-mammals-vertebrate-dog-breed-cute-cat-dog-like-mammal-small-to-medium-sized-cats-cat-like-mammal-saarloos-wolfdog-dog-breed-group-1044952.jpg', help="URL or local path to the image")
    parser.add_argument("--output", type=str, default="output.png", help="Path to save the output plot")

    args = parser.parse_args()
    process_image(args.image, args.output)
