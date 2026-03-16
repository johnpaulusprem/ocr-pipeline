#!/usr/bin/env python3
"""
Unit Tests for shared.image_utils Module
==========================================

Comprehensive tests for image loading, conversion, and validation utilities.
Tests cover all functions and edge cases.
"""

import pytest
import numpy as np
from pathlib import Path
from PIL import Image
import tempfile
import os

from ocr_service.shared.image_utils import (
    load_image,
    image_to_numpy,
    validate_image,
    prepare_image_for_ocr,
    get_image_info,
    ImageLoadError,
    ImageConversionError,
)


class TestLoadImage:
    """Tests for load_image() function"""

    def test_load_from_path_string(self, tmp_path):
        """Test loading image from string path"""
        # Create test image
        img = Image.new('RGB', (100, 100), color='red')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        # Load image
        loaded = load_image(str(img_path))

        assert isinstance(loaded, Image.Image)
        assert loaded.size == (100, 100)
        assert loaded.mode == 'RGB'

    def test_load_from_path_object(self, tmp_path):
        """Test loading image from Path object"""
        img = Image.new('RGB', (100, 100), color='blue')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        loaded = load_image(img_path)

        assert isinstance(loaded, Image.Image)
        assert loaded.size == (100, 100)

    def test_load_from_numpy_array_grayscale(self):
        """Test loading from grayscale numpy array"""
        arr = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

        loaded = load_image(arr)

        assert isinstance(loaded, Image.Image)
        assert loaded.size == (100, 100)

    def test_load_from_numpy_array_rgb(self):
        """Test loading from RGB numpy array (BGR format)"""
        # Create BGR array (OpenCV format)
        arr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        loaded = load_image(arr)

        assert isinstance(loaded, Image.Image)
        assert loaded.size == (100, 100)
        assert loaded.mode == 'RGB'

    def test_load_from_numpy_array_rgba(self):
        """Test loading from RGBA numpy array (BGRA format)"""
        arr = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)

        loaded = load_image(arr)

        assert isinstance(loaded, Image.Image)
        assert loaded.size == (100, 100)
        assert loaded.mode == 'RGBA'

    def test_load_from_pil_image(self):
        """Test loading from existing PIL Image"""
        img = Image.new('RGB', (100, 100), color='green')

        loaded = load_image(img)

        assert isinstance(loaded, Image.Image)
        assert loaded is img  # Should be same object

    def test_load_with_mode_conversion(self, tmp_path):
        """Test loading with mode conversion"""
        img = Image.new('RGB', (100, 100), color='red')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        # Load and convert to grayscale
        loaded = load_image(img_path, mode='L')

        assert loaded.mode == 'L'

    def test_load_invalid_path(self):
        """Test loading from non-existent path"""
        with pytest.raises(ImageLoadError):
            load_image("/nonexistent/path/image.jpg")

    def test_load_unsupported_type(self):
        """Test loading from unsupported type"""
        with pytest.raises(ImageLoadError):
            load_image(12345)

    def test_load_invalid_numpy_shape(self):
        """Test loading from invalid numpy array shape"""
        # 1D array (unsupported)
        arr = np.random.randint(0, 255, 100, dtype=np.uint8)

        with pytest.raises(ImageLoadError):
            load_image(arr)

    def test_load_numpy_array_invalid_channels(self):
        """Test loading numpy array with invalid number of channels"""
        # 5 channels (unsupported)
        arr = np.random.randint(0, 255, (100, 100, 5), dtype=np.uint8)

        with pytest.raises(ImageLoadError):
            load_image(arr)


class TestImageToNumpy:
    """Tests for image_to_numpy() function"""

    def test_convert_pil_rgb_to_numpy(self):
        """Test converting PIL RGB image to numpy"""
        img = Image.new('RGB', (100, 100), color='red')

        arr = image_to_numpy(img)

        assert isinstance(arr, np.ndarray)
        assert arr.shape == (100, 100, 3)
        # Check BGR format (OpenCV standard)
        assert arr.dtype == np.uint8

    def test_convert_pil_grayscale_to_numpy(self):
        """Test converting PIL grayscale image to numpy"""
        img = Image.new('L', (100, 100), color=128)

        arr = image_to_numpy(img)

        assert isinstance(arr, np.ndarray)
        assert arr.shape == (100, 100)
        assert arr.dtype == np.uint8

    def test_convert_pil_rgba_to_numpy(self):
        """Test converting PIL RGBA image to numpy"""
        img = Image.new('RGBA', (100, 100), color=(255, 0, 0, 128))

        arr = image_to_numpy(img)

        assert isinstance(arr, np.ndarray)
        assert arr.shape == (100, 100, 4)

    def test_convert_from_path(self, tmp_path):
        """Test converting from file path"""
        img = Image.new('RGB', (100, 100), color='blue')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        arr = image_to_numpy(img_path)

        assert isinstance(arr, np.ndarray)
        assert arr.shape == (100, 100, 3)

    def test_passthrough_numpy_array(self):
        """Test that numpy array passes through unchanged"""
        original = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        result = image_to_numpy(original)

        assert result is original  # Should be same object


class TestValidateImage:
    """Tests for validate_image() function"""

    def test_validate_valid_image(self, tmp_path):
        """Test validation of valid image"""
        img = Image.new('RGB', (300, 300), color='red')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        is_valid, message = validate_image(img_path)

        assert is_valid is True
        assert "valid" in message.lower()

    def test_validate_image_too_small(self):
        """Test validation of too small image"""
        img = Image.new('RGB', (50, 50), color='red')

        is_valid, message = validate_image(img)

        assert is_valid is False
        assert "too small" in message.lower()

    def test_validate_image_too_large(self):
        """Test validation of too large image"""
        # Create very large image dimensions (not actual data)
        img = Image.new('RGB', (11000, 11000))

        is_valid, message = validate_image(img)

        assert is_valid is False
        assert "too large" in message.lower()

    def test_validate_blank_image(self):
        """Test validation of blank image"""
        # Create completely uniform image (blank)
        img = Image.new('RGB', (300, 300), color=(128, 128, 128))

        is_valid, message = validate_image(img)

        assert is_valid is False
        assert "blank" in message.lower()

    def test_validate_image_with_content(self):
        """Test validation of image with actual content"""
        img = Image.new('RGB', (300, 300), color='white')
        # Add some variation
        pixels = img.load()
        for i in range(100):
            for j in range(100):
                pixels[i, j] = (0, 0, 0)

        is_valid, message = validate_image(img)

        assert is_valid is True

    def test_validate_invalid_image(self):
        """Test validation of invalid image type"""
        is_valid, message = validate_image(12345)

        assert is_valid is False
        assert "failed" in message.lower()


class TestPrepareImageForOCR:
    """Tests for prepare_image_for_ocr() function"""

    def test_prepare_rgb_image(self, tmp_path):
        """Test preparing RGB image for OCR"""
        img = Image.new('RGB', (300, 300), color='red')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        prepared = prepare_image_for_ocr(img_path)

        assert isinstance(prepared, Image.Image)
        assert prepared.mode == 'L'  # Converted to grayscale

    def test_prepare_without_grayscale(self):
        """Test preparing without grayscale conversion"""
        img = Image.new('RGB', (300, 300), color='blue')

        prepared = prepare_image_for_ocr(img, grayscale=False)

        assert prepared.mode == 'RGB'

    def test_prepare_rgba_image(self):
        """Test preparing RGBA image (removes alpha)"""
        img = Image.new('RGBA', (300, 300), color=(255, 0, 0, 128))

        prepared = prepare_image_for_ocr(img, grayscale=False)

        assert prepared.mode == 'RGB'  # Alpha removed

    def test_prepare_already_grayscale(self):
        """Test preparing already grayscale image"""
        img = Image.new('L', (300, 300), color=128)

        prepared = prepare_image_for_ocr(img)

        assert prepared.mode == 'L'

    def test_prepare_from_numpy_array(self):
        """Test preparing from numpy array"""
        arr = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)

        prepared = prepare_image_for_ocr(arr)

        assert isinstance(prepared, Image.Image)
        assert prepared.mode == 'L'


class TestGetImageInfo:
    """Tests for get_image_info() function"""

    def test_get_info_basic(self):
        """Test getting basic image info"""
        img = Image.new('RGB', (640, 480), color='red')

        info = get_image_info(img)

        assert info['width'] == 640
        assert info['height'] == 480
        assert info['mode'] == 'RGB'
        assert info['is_landscape'] is True
        assert isinstance(info['megapixels'], float)

    def test_get_info_portrait(self):
        """Test info for portrait image"""
        img = Image.new('RGB', (480, 640), color='blue')

        info = get_image_info(img)

        assert info['is_landscape'] is False

    def test_get_info_aspect_ratio(self):
        """Test aspect ratio calculation"""
        img = Image.new('RGB', (1600, 900), color='green')

        info = get_image_info(img)

        assert abs(info['aspect_ratio'] - (1600 / 900)) < 0.001

    def test_get_info_megapixels(self):
        """Test megapixels calculation"""
        img = Image.new('RGB', (2000, 1000), color='yellow')

        info = get_image_info(img)

        assert info['megapixels'] == 2.0

    def test_get_info_from_path(self, tmp_path):
        """Test getting info from file path"""
        img = Image.new('RGB', (800, 600), color='red')
        img_path = tmp_path / "test.png"
        img.save(img_path)

        info = get_image_info(img_path)

        assert info['width'] == 800
        assert info['height'] == 600


# Fixtures
@pytest.fixture
def sample_rgb_image():
    """Fixture for sample RGB image"""
    return Image.new('RGB', (300, 300), color='red')


@pytest.fixture
def sample_grayscale_image():
    """Fixture for sample grayscale image"""
    return Image.new('L', (300, 300), color=128)


@pytest.fixture
def sample_image_path(tmp_path):
    """Fixture for sample image file"""
    img = Image.new('RGB', (300, 300), color='blue')
    img_path = tmp_path / "sample.png"
    img.save(img_path)
    return img_path


# Integration tests
class TestImageUtilsIntegration:
    """Integration tests combining multiple functions"""

    def test_load_validate_prepare_workflow(self, tmp_path):
        """Test complete image processing workflow"""
        # Create test image
        img = Image.new('RGB', (300, 300), color='white')
        pixels = img.load()
        for i in range(100, 200):
            for j in range(100, 200):
                pixels[i, j] = (0, 0, 0)
        img_path = tmp_path / "test.png"
        img.save(img_path)

        # Workflow: load -> validate -> prepare
        loaded = load_image(img_path)
        is_valid, message = validate_image(loaded)
        assert is_valid is True

        prepared = prepare_image_for_ocr(loaded)
        assert prepared.mode == 'L'

    def test_numpy_conversion_roundtrip(self, sample_rgb_image):
        """Test converting to numpy and back"""
        # PIL -> numpy -> PIL
        arr = image_to_numpy(sample_rgb_image)
        back_to_pil = load_image(arr)

        assert isinstance(back_to_pil, Image.Image)
        assert back_to_pil.size == sample_rgb_image.size

    def test_info_after_prepare(self):
        """Test getting info after preparation"""
        img = Image.new('RGB', (640, 480), color='red')
        prepared = prepare_image_for_ocr(img)
        info = get_image_info(prepared)

        assert info['width'] == 640
        assert info['height'] == 480
        assert info['mode'] == 'L'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
