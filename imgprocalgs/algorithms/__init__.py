
__ALGORITHMS__ = [
    # resizing
    'nearest_neighbour',
    'bilinear_interpolation',
    'bicubic_interpolation',

    # tone
    'sepia',

    # other
    'negative'
]

# Export base class and GenAI classes
from imgprocalgs.algorithms.base import BaseImageAlgorithm
from imgprocalgs.algorithms.genai_enhancement import GenAIImageEnhancement, GenAIImageEnhancementStub
from imgprocalgs.algorithms.genai_ghibli import GenAIGhibliStyleConverter, GenAIGhibliStyleConverterStub

__all__ = [
    'BaseImageAlgorithm',
    'GenAIImageEnhancement',
    'GenAIImageEnhancementStub',
    'GenAIGhibliStyleConverter',
    'GenAIGhibliStyleConverterStub',
]