"""Tests for Python packaging configuration."""
import tomllib
from pathlib import Path


def test_pyproject_toml_exists():
    """pyproject.toml must exist at project root."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    assert toml_path.exists(), "pyproject.toml not found at project root"


def test_pyproject_toml_valid():
    """pyproject.toml must be valid TOML with required sections."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    assert "build-system" in data
    assert data["build-system"]["build-backend"] == "hatchling.build"
    assert "project" in data
    assert data["project"]["name"] == "ocr-service"
    assert data["project"]["requires-python"] == ">=3.11"
    assert "dependencies" in data["project"]
    assert "fastapi>=0.104" in data["project"]["dependencies"]
    assert "python-multipart>=0.0.6" in data["project"]["dependencies"]


def test_pyproject_optional_dependencies():
    """Optional dependency groups must be defined."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    optional = data["project"]["optional-dependencies"]
    assert "surya" in optional
    assert "tesseract" in optional
    assert "easyocr" in optional
    assert "vlm" in optional
    assert "science" in optional
    assert "dev" in optional
    assert "all" in optional


def test_pytest_config_in_pyproject():
    """pytest configuration must be in pyproject.toml."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    pytest_config = data["tool"]["pytest"]["ini_options"]
    assert pytest_config["testpaths"] == ["tests"]
    assert pytest_config["pythonpath"] == ["src"]


def test_hatch_build_config():
    """Hatch build config must output to src/compiled/dist."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    assert data["tool"]["hatch"]["build"]["directory"] == "src/compiled/dist"
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/ocr_service"]


def test_compiled_directory_exists():
    """src/compiled/ directory structure must exist."""
    root = Path(__file__).parent.parent
    assert (root / "src" / "compiled" / "bytecode").is_dir()
    assert (root / "src" / "compiled" / "dist").is_dir()


def test_gitignore_exists():
    """.gitignore must exist at project root."""
    root = Path(__file__).parent.parent
    gitignore = root / ".gitignore"
    assert gitignore.exists()
    content = gitignore.read_text()
    assert "src/compiled/bytecode/" in content
    assert "src/compiled/dist/" in content
    assert "*.egg-info/" in content
    assert "__pycache__/" in content


def test_main_module_exists():
    """__main__.py must exist for python -m ocr_service."""
    main_path = Path(__file__).parent.parent / "src" / "ocr_service" / "__main__.py"
    assert main_path.exists()


def test_main_module_imports_create_app():
    """__main__.py must import create_app."""
    import ast
    main_path = Path(__file__).parent.parent / "src" / "ocr_service" / "__main__.py"
    source = main_path.read_text()
    tree = ast.parse(source)
    import_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.names:
            for alias in node.names:
                import_names.append(alias.name)
    assert "create_app" in import_names
