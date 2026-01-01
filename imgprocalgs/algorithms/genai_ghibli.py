"""GenAI-based image converter to Ghibli style"""
import os
import io
import base64
from typing import Optional
from PIL import Image as PillowImage
from imgprocalgs.algorithms.base import BaseImageAlgorithm


class GenAIGhibliStyleConverter(BaseImageAlgorithm):
    """
    GenAI-based image converter to Studio Ghibli style.
    Uses AI services to transform images into Ghibli anime style.
    """
    
    def __init__(
        self,
        image_path: str,
        destination_path: str,
        api_key: Optional[str] = None,
        service: str = "replicate",
        user_prompt: Optional[str] = None
    ):
        """
        Initialize GenAI Ghibli style converter.
        
        :param image_path: Path to the input image
        :param destination_path: Path where the output image will be saved
        :param api_key: API key for the GenAI service (default: from environment)
        :param service: Service to use ('replicate', 'openai', etc.)
        :param user_prompt: Optional text prompt for additional style instructions
        """
        super().__init__(image_path, destination_path)
        self.api_key = api_key or os.getenv("REPLICATE_API_TOKEN") or os.getenv("OPENAI_API_KEY")
        self.service = service.lower()
        base_prompt = "Convert this image to Studio Ghibli anime style, with vibrant colors, soft lighting, and the characteristic Ghibli aesthetic"
        self.user_prompt = f"{base_prompt}. {user_prompt}" if user_prompt else base_prompt
        self.output_filename = "output_ghibli_style.jpg"
        
        # Allow None API key for stub mode
        self._use_stub = not self.api_key
    
    def _encode_image_to_base64(self) -> str:
        """Encode the input image to base64 string."""
        with open(self.image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def _call_replicate_api(self) -> bytes:
        """Call Replicate API for Ghibli style conversion."""
        try:
            import replicate
        except ImportError:
            raise ImportError(
                "replicate package is required. Install it with: pip install replicate"
            )
        
        # Set API token
        os.environ["REPLICATE_API_TOKEN"] = self.api_key
        
        # Use a style transfer model that can convert to Ghibli style
        # Example model - you may need to find the best model for Ghibli style
        # Common models: "lambdalabs/sd-image-variations-diffusers" or custom fine-tuned models
        
        # For Ghibli style, you might use:
        # - A fine-tuned Stable Diffusion model
        # - A style transfer model
        # - Or a custom model trained on Ghibli artwork
        
        try:
            output = replicate.run(
                "stability-ai/sdxl:39ed52f2a78e934b3ba6e2a89f5b1c712de7dfea535525255b1aa35c5565e08b",
                input={
                    "prompt": self.user_prompt,
                    "image": open(self.image_path, "rb"),
                    "num_outputs": 1,
                    "guidance_scale": 7.5,
                    "num_inference_steps": 50
                }
            )
            
            # Download the result
            import requests
            if isinstance(output, list) and len(output) > 0:
                response = requests.get(output[0])
                return response.content
            elif isinstance(output, str):
                response = requests.get(output)
                return response.content
            else:
                raise ValueError("Unexpected output format from Replicate API")
        except Exception as e:
            raise RuntimeError(f"Error calling Replicate API: {str(e)}")
    
    def _call_openai_api(self) -> bytes:
        """Call OpenAI API for Ghibli style conversion using DALL-E."""
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package is required. Install it with: pip install openai"
            )
        
        client = openai.OpenAI(api_key=self.api_key)
        
        # Use DALL-E 3 for image generation based on the input image
        # Note: DALL-E doesn't directly support image-to-image, so we'd need
        # to use the vision API to describe the image first, then generate
        
        # This is a simplified approach - in production, you'd want to use
        # a service that supports image-to-image transformation
        
        image_base64 = self._encode_image_to_base64()
        
        # First, get a description of the image
        response = client.chat.completions.create(
            model="gpt-4-vision-preview",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this image in detail, focusing on the main subjects, colors, and composition."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=300
        )
        
        description = response.choices[0].message.content
        
        # Then generate a Ghibli-style version
        generation_response = client.images.generate(
            model="dall-e-3",
            prompt=f"{self.user_prompt}. Based on this description: {description}",
            size="1024x1024",
            quality="standard",
            n=1,
        )
        
        # Download the generated image
        import requests
        image_url = generation_response.data[0].url
        response = requests.get(image_url)
        return response.content
    
    def process(self) -> None:
        """
        Process the image to convert it to Ghibli style.
        """
        if self._use_stub:
            self._process_stub()
            return
        
        try:
            if self.service == "replicate":
                enhanced_image_data = self._call_replicate_api()
            elif self.service == "openai":
                enhanced_image_data = self._call_openai_api()
            else:
                raise ValueError(f"Unsupported service: {self.service}")
            
            # Save the converted image
            enhanced_image = PillowImage.open(io.BytesIO(enhanced_image_data))
            self.save_image(enhanced_image, self.output_filename)
        except Exception as e:
            print(f"Error processing with GenAI API: {e}")
            print("Falling back to stub implementation...")
            self._process_stub()
    
    def _process_stub(self) -> None:
        """Stub implementation when API is not available."""
        import shutil
        output_path = os.path.join(self.destination_path, self.output_filename)
        shutil.copy(self.image_path, output_path)
        print(f"Ghibli Style Converter (stub): Processing with prompt: '{self.user_prompt}'")
        print("Note: This is a stub implementation. Install replicate or openai packages and set API keys for full functionality.")


# Simplified stub version for demonstration
class GenAIGhibliStyleConverterStub(BaseImageAlgorithm):
    """
    Stub implementation of GenAI Ghibli style converter for demonstration.
    In production, replace with actual API calls.
    """
    
    def __init__(
        self,
        image_path: str,
        destination_path: str,
        api_key: Optional[str] = None,
        service: str = "replicate",
        user_prompt: Optional[str] = None
    ):
        super().__init__(image_path, destination_path)
        self.api_key = api_key
        self.service = service
        base_prompt = "Convert to Studio Ghibli style"
        self.user_prompt = f"{base_prompt}. {user_prompt}" if user_prompt else base_prompt
        self.output_filename = "output_ghibli_style.jpg"
    
    def process(self) -> None:
        """
        Process the image. This is a stub implementation.
        Replace with actual GenAI API calls in production.
        """
        # For now, just copy the image as a placeholder
        import shutil
        output_path = os.path.join(self.destination_path, self.output_filename)
        shutil.copy(self.image_path, output_path)
        
        print(f"Ghibli Style Converter (stub): Processing with prompt: '{self.user_prompt}'")
        print("Note: This is a stub implementation. Replace with actual API calls.")

