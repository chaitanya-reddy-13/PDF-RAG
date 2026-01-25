"""PDF parsing service for extracting text, tables, and images from PDF documents."""

import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import camelot
from loguru import logger
from unstructured.partition.pdf import partition_pdf

from app.models.pdf_content import ContentType, PDFContent


def check_poppler_installed() -> Tuple[bool, str]:
    """
    Check if poppler utilities are installed and accessible.

    Returns:
        Tuple of (is_installed, message). If installed, message is empty.
        If not installed, message contains installation instructions.
    """
    # Check for pdfinfo command (part of poppler)
    pdfinfo_path = shutil.which("pdfinfo")
    if pdfinfo_path:
        try:
            # Try to run pdfinfo to verify it works
            result = subprocess.run(
                ["pdfinfo", "-v"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 or "pdfinfo" in result.stderr.lower():
                return True, ""
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass

    # Poppler not found - provide installation instructions
    import platform

    system = platform.system().lower()
    if system == "windows":
        message = (
            "Poppler is not installed or not in PATH.\n\n"
            "To install poppler on Windows:\n"
            "1. Download poppler from: https://github.com/oschwartz10612/poppler-windows/releases/\n"
            "2. Extract the zip file to a location (e.g., C:\\poppler)\n"
            "3. Add the 'bin' folder to your system PATH:\n"
            "   - Open System Properties > Environment Variables\n"
            "   - Edit the 'Path' variable\n"
            "   - Add: C:\\poppler\\Library\\bin (or your extraction path\\bin)\n"
            "4. Restart your terminal/IDE\n"
            "5. Verify installation by running: pdfinfo -v\n\n"
            "Alternatively, use conda: conda install -c conda-forge poppler"
        )
    elif system == "darwin":  # macOS
        message = (
            "Poppler is not installed or not in PATH.\n\n"
            "To install poppler on macOS:\n"
            "brew install poppler\n\n"
            "Or using conda:\n"
            "conda install -c conda-forge poppler"
        )
    else:  # Linux
        message = (
            "Poppler is not installed or not in PATH.\n\n"
            "To install poppler on Linux:\n"
            "Ubuntu/Debian: sudo apt-get install poppler-utils\n"
            "Fedora/RHEL: sudo dnf install poppler-utils\n"
            "Arch: sudo pacman -S poppler\n\n"
            "Or using conda:\n"
            "conda install -c conda-forge poppler"
        )

    return False, message


class PDFParser:
    """Service for parsing PDF documents and extracting structured content."""

    def __init__(
        self,
        output_image_dir: Optional[Path] = None,
        table_flavor: str = "lattice",
        check_poppler: bool = True,
    ):
        """
        Initialize the PDF parser.

        Args:
            output_image_dir: Directory to save extracted images. If None, uses
                'data/processed/images' relative to project root.
            table_flavor: Table extraction flavor for camelot ('lattice' or 'stream').
                'lattice' works better for tables with clear borders, 'stream' for
                tables without borders.
            check_poppler: If True, check if poppler is installed during initialization.
                Set to False to skip the check (useful if you know it's installed).
        """
        if output_image_dir is None:
            # Default to data/processed/images
            project_root = Path(__file__).parent.parent.parent
            output_image_dir = project_root / "data" / "processed" / "images"

        self.output_image_dir = Path(output_image_dir)
        self.output_image_dir.mkdir(parents=True, exist_ok=True)
        self.table_flavor = table_flavor

        # Check poppler installation if requested
        if check_poppler:
            is_installed, message = check_poppler_installed()
            if not is_installed:
                logger.warning(
                    f"Poppler not found. PDF parsing may fail.\n{message}"
                )

        logger.info(
            f"PDFParser initialized with image output directory: {self.output_image_dir}"
        )

    def parse(self, pdf_path: str | Path) -> List[PDFContent]:
        """
        Parse a PDF file and extract all content (text, tables, images).

        Args:
            pdf_path: Path to the PDF file to parse.

        Returns:
            List of PDFContent objects containing extracted content.

        Raises:
            FileNotFoundError: If the PDF file does not exist.
            ValueError: If the file is not a valid PDF.
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        if not pdf_path.suffix.lower() == ".pdf":
            raise ValueError(f"File is not a PDF: {pdf_path}")

        logger.info(f"Starting PDF parsing for: {pdf_path}")

        all_content: List[PDFContent] = []

        try:
            # Extract text and images using unstructured
            text_and_images = self._extract_text_and_images(pdf_path)
            all_content.extend(text_and_images)

            # Extract tables using camelot
            tables = self._extract_tables(pdf_path)
            all_content.extend(tables)

            logger.info(
                f"Successfully parsed PDF: {pdf_path}. "
                f"Extracted {len(all_content)} content items "
                f"({sum(1 for c in all_content if c.content_type == ContentType.TEXT)} text, "
                f"{sum(1 for c in all_content if c.content_type == ContentType.TABLE)} tables, "
                f"{sum(1 for c in all_content if c.content_type == ContentType.IMAGE)} images)"
            )

        except Exception as e:
            logger.error(f"Error parsing PDF {pdf_path}: {str(e)}", exc_info=True)
            raise

        return all_content

    def _extract_text_and_images(self, pdf_path: Path) -> List[PDFContent]:
        """
        Extract text paragraphs and images from PDF using unstructured.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of PDFContent objects for text and images.
        """
        logger.debug(f"Extracting text and images from: {pdf_path}")

        content_items: List[PDFContent] = []

        try:
            # Partition PDF with strategy for extracting both text and images
            elements = partition_pdf(
                filename=str(pdf_path),
                strategy="hi_res",  # High resolution for better accuracy
                infer_table_structure=False,  # We use camelot for tables
                extract_images_in_pdf=True,  # Extract images
                image_output_dir_path=str(self.output_image_dir),
            )

            for element in elements:
                # Get metadata - handle both dict and object attributes
                metadata = getattr(element, "metadata", None)
                if metadata is None:
                    page_number = 1
                elif isinstance(metadata, dict):
                    page_number = metadata.get("page_number", 1)
                else:
                    page_number = getattr(metadata, "page_number", 1)

                # Determine content type based on element type
                element_type = type(element).__name__

                if element_type in ["Image", "Figure"]:
                    # Image element - check for image_path in metadata
                    image_path = None
                    if isinstance(metadata, dict):
                        image_path = metadata.get("image_path")
                    elif metadata is not None:
                        image_path = getattr(metadata, "image_path", None)

                    # Also check if element has image_path attribute directly
                    if not image_path:
                        image_path = getattr(element, "image_path", None)

                    if image_path and os.path.exists(image_path):
                        # Get coordinates if available
                        coordinates = None
                        if isinstance(metadata, dict):
                            coordinates = metadata.get("coordinates")
                        elif metadata is not None:
                            coordinates = getattr(metadata, "coordinates", None)

                        content_items.append(
                            PDFContent(
                                content_type=ContentType.IMAGE,
                                content=str(image_path),
                                page_number=page_number,
                                metadata={
                                    "element_type": element_type,
                                    "original_filename": os.path.basename(image_path),
                                    "coordinates": coordinates,
                                },
                            )
                        )
                        logger.debug(
                            f"Extracted image from page {page_number}: {image_path}"
                        )

                elif hasattr(element, "text") and element.text.strip():
                    # Text element (paragraph, heading, etc.)
                    content_items.append(
                        PDFContent(
                            content_type=ContentType.TEXT,
                            content=element.text.strip(),
                            page_number=page_number,
                            metadata={
                                "element_type": element_type,
                                "category": getattr(element, "category", None),
                            },
                        )
                    )
                    logger.debug(
                        f"Extracted text from page {page_number}: "
                        f"{len(element.text)} characters"
                    )

        except Exception as e:
            error_msg = str(e)
            # Check if error is related to poppler
            if "poppler" in error_msg.lower() or "page count" in error_msg.lower():
                is_installed, install_msg = check_poppler_installed()
                if not is_installed:
                    logger.error(
                        f"Error extracting text and images from {pdf_path}: {error_msg}\n\n"
                        f"{install_msg}"
                    )
                    raise RuntimeError(
                        f"Poppler is required for PDF parsing but is not installed.\n\n{install_msg}"
                    ) from e

            logger.error(
                f"Error extracting text and images from {pdf_path}: {error_msg}",
                exc_info=True,
            )
            raise

        return content_items

    def _extract_tables(self, pdf_path: Path) -> List[PDFContent]:
        """
        Extract tables from PDF using camelot.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of PDFContent objects for tables.
        """
        logger.debug(f"Extracting tables from: {pdf_path}")

        content_items: List[PDFContent] = []

        try:
            # Extract tables from all pages
            tables = camelot.read_pdf(
                str(pdf_path),
                flavor=self.table_flavor,
                pages="all",
            )

            if not tables:
                logger.debug(f"No tables found in {pdf_path}")
                return content_items

            logger.info(f"Found {len(tables)} tables in {pdf_path}")

            for idx, table in enumerate(tables):
                # Convert table to list of dictionaries (one dict per row)
                # First row is typically headers
                df = table.df

                # Convert DataFrame to list of dictionaries
                table_data = df.to_dict("records")

                # Get page number - camelot Table objects have a 'page' attribute
                page_number = getattr(table, "page", 1)
                if isinstance(page_number, str):
                    # Sometimes page is a string like "1", convert to int
                    try:
                        page_number = int(page_number)
                    except (ValueError, TypeError):
                        page_number = 1

                content_items.append(
                    PDFContent(
                        content_type=ContentType.TABLE,
                        content=table_data,
                        page_number=page_number,
                        metadata={
                            "table_index": idx,
                            "accuracy": getattr(table, "accuracy", None),
                            "whitespace": getattr(table, "whitespace", None),
                            "shape": list(df.shape),  # (rows, columns)
                        },
                    )
                )

                logger.debug(
                    f"Extracted table {idx + 1} from page {page_number}: "
                    f"{df.shape[0]} rows x {df.shape[1]} columns"
                )

        except Exception as e:
            logger.warning(
                f"Error extracting tables from {pdf_path}: {str(e)}. "
                f"Continuing without tables.",
                exc_info=True,
            )
            # Don't raise - tables are optional, continue without them

        return content_items

