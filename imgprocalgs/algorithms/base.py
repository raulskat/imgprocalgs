"""Base class for all image processing algorithms"""
import abc
import os
from typing import Optional
from PIL import Image as PillowImage
from imgprocalgs.algorithms.utilities import Image, create_empty_image


class BaseImageAlgorithm(metaclass=abc.ABCMeta):
    """
    Base class for all image processing algorithms.
    Provides common functionality for loading, processing, and saving images.
    """
    
    def __init__(self, image_path: str, destination_path: str):
        """
        Initialize the base algorithm.
        
        :param image_path: Path to the input image
        :param destination_path: Path where the output image will be saved
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        self.image_path = image_path
        self.destination_path = destination_path
        
        # Ensure destination directory exists
        os.makedirs(destination_path, exist_ok=True)
        
        # Load the input image
        self.image = Image(image_path)
        self.width, self.height = self.image.get_size()
        self.pixels = self.image.pixels
    
    @abc.abstractmethod
    def process(self) -> None:
        """
        Process the image. This method must be implemented by subclasses.
        """
        pass
    
    def get_new_image(self, width: Optional[int] = None, height: Optional[int] = None) -> PillowImage:
        """
        Create a new empty image with the specified dimensions.
        If dimensions are not provided, uses the input image dimensions.
        
        :param width: Width of the new image (default: input image width)
        :param height: Height of the new image (default: input image height)
        :return: A new PIL Image object
        """
        if width is None:
            width = self.width
        if height is None:
            height = self.height
        return create_empty_image(width, height)
    
    def save_image(self, image: PillowImage, filename: str) -> str:
        """
        Save an image to the destination path.
        
        :param image: PIL Image object to save
        :param filename: Name of the output file
        :return: Full path to the saved image
        """
        output_path = os.path.join(self.destination_path, filename)
        image.save(output_path)
        return output_path
    
    def get_size(self) -> tuple:
        """
        Get the size of the input image.
        
        :return: Tuple of (width, height)
        """
        return self.width, self.height

