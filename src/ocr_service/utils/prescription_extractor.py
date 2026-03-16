"""
Proper Prescription Extraction Class
Extracts data from prescription images in input directory and saves to output directory
"""

import os
import json
import cv2
import pytesseract
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path


class PrescriptionExtractor:
    """
    A comprehensive prescription extraction class that processes medical prescription images
    and extracts structured data including patient info, medications, and clinical data.
    """
    
    def __init__(self, input_dir: str = "input", output_dir: str = "output"):
        """
        Initialize the prescription extractor.
        
        Args:
            input_dir: Directory containing prescription images
            output_dir: Directory to save extracted data
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # Create output directory if it doesn't exist
        self.output_dir.mkdir(exist_ok=True)
        
        # Supported image extensions
        self.supported_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp'}
        
        # Tesseract configuration for medical documents
        self.tesseract_config = '--oem 1 --psm 6 -c preserve_interword_spaces=1'
        
        # Medical patterns for extraction
        self.patterns = {
            'patient_name': r'(?:NAME|Patient|Mr\.|Mrs\.|Ms\.)\s*[:\-]?\s*([A-Z][A-Z\s\.]+)',
            'age': r'(?:AGE|Age)\s*[:\-]?\s*(\d+)\s*(?:Years?|Y|yrs?)',
            'gender': r'(?:GENDER|Gender|Sex)\s*[:\-]?\s*(MALE|FEMALE|M|F)',
            'date': r'(?:DATE|Date)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})',
            'doctor': r'(?:Dr\.|Doctor|DR\.)\s*([A-Z][A-Za-z\s\.]+)',
            'hospital': r'(?:Hospital|Clinic|Centre|Center)\s*[:\-]?\s*([A-Z][A-Za-z\s]+)',
            'mobile': r'(?:Mobile|Mob|Ph|Phone)\s*[:\-]?\s*(\d{10})',
            'mrn': r'(?:MRN|ID|Patient\s*ID)\s*[:\-]?\s*([A-Z0-9]+)',
            'bp': r'(?:BP|Blood\s*Pressure)\s*[:\-]?\s*(\d{2,3}\/\d{2,3})',
            'weight': r'(?:Weight|Wt)\s*[:\-]?\s*(\d+)\s*(?:kg|Kg|KG)',
            'height': r'(?:Height|Ht)\s*[:\-]?\s*(\d+)\s*(?:cm|Cm|CM)',
        }
        
        # Medication patterns - improved for better extraction
        self.medication_patterns = {
            'tablet': [
                r'TAB\.?\s*([A-Z][A-Za-z\s\-0-9]+?)(?:\s*-?\s*(\d+\.?\d*\s*(?:mg|MG|g|G)))?',
                r'([A-Z][A-Za-z\s\-0-9]+?)\s*(\d+\.?\d*\s*(?:mg|MG|g|G))\s*TAB',
                r'TAB\.\s*([A-Z][A-Za-z\-0-9]+)(\d+)?',
                r'([A-Z][A-Za-z]+)\s*(\d+\.?\d*(?:mg|MG))',
            ],
            'capsule': [
                r'CAP\.?\s*([A-Z][A-Za-z\s\-0-9]+?)(?:\s*-?\s*(\d+\.?\d*\s*(?:mg|MG|g|G)))?',
                r'([A-Z][A-Za-z\s\-0-9]+?)\s*(\d+\.?\d*\s*(?:mg|MG|g|G))\s*CAP',
            ],
            'syrup': [
                r'SYP\.?\s*([A-Z][A-Za-z\s\-0-9]+?)(?:\s*-?\s*(\d+\.?\d*\s*(?:ml|ML|g|G)))?',
                r'SYRUP\.?\s*([A-Z][A-Za-z\s\-0-9]+?)(?:\s*-?\s*(\d+\.?\d*\s*(?:ml|ML|g|G)))?',
            ],
            'injection': [
                r'INJ\.?\s*([A-Z][A-Za-z\s\-0-9]+?)(?:\s*-?\s*(\d+\.?\d*\s*(?:mg|MG|ml|ML)))?',
            ],
        }

    def preprocess_image(self, image_path: Path) -> Optional[Any]:
        """
        Preprocess the image for better OCR results.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Preprocessed image or None if failed
        """
        try:
            # Read image
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Apply denoising
            denoised = cv2.fastNlMeansDenoising(gray)
            
            # Apply adaptive threshold for better text extraction
            binary = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # Morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            return cleaned
            
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None

    def extract_text_from_image(self, image_path: Path) -> Optional[str]:
        """
        Extract text from prescription image using OCR.
        
        Args:
            image_path: Path to the prescription image
            
        Returns:
            Extracted text or None if failed
        """
        try:
            # Preprocess image
            processed_img = self.preprocess_image(image_path)
            if processed_img is None:
                # Fallback to original image
                img = cv2.imread(str(image_path))
                if img is None:
                    return None
                processed_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Extract text using Tesseract
            text = pytesseract.image_to_string(processed_img, config=self.tesseract_config)
            
            return text.strip()
            
        except Exception as e:
            print(f"Error extracting text from {image_path}: {e}")
            return None

    def extract_patient_info(self, text: str) -> Dict[str, Any]:
        """
        Extract patient information from OCR text.
        
        Args:
            text: OCR extracted text
            
        Returns:
            Dictionary containing patient information
        """
        patient_info = {}
        
        for field, pattern in self.patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                patient_info[field] = match.group(1).strip()
        
        return patient_info

    def extract_medications(self, text: str) -> List[Dict[str, str]]:
        """
        Extract medications from OCR text.
        
        Args:
            text: OCR extracted text
            
        Returns:
            List of medications with names and dosages
        """
        medications = []
        found_meds = set()  # To avoid duplicates
        
        for med_type, patterns in self.medication_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                for match in matches:
                    if isinstance(match, tuple):
                        name = match[0].strip()
                        dosage = match[1].strip() if len(match) > 1 and match[1] else "Not specified"
                    else:
                        name = match.strip()
                        dosage = "Not specified"
                    
                    # Clean up the name
                    name = re.sub(r'\s+', ' ', name)  # Multiple spaces to single
                    name = name.strip('.-')  # Remove trailing dots and dashes
                    
                    # Filter conditions
                    if (name and len(name) > 2 and 
                        not name.isdigit() and 
                        name not in ['TAB', 'CAP', 'SYP', 'INJ'] and
                        name.lower() not in found_meds):
                        
                        medications.append({
                            'type': med_type,
                            'name': name,
                            'dosage': dosage
                        })
                        found_meds.add(name.lower())
        
        return medications

    def extract_clinical_data(self, text: str) -> Dict[str, Any]:
        """
        Extract clinical data like diagnosis, complaints, etc.
        
        Args:
            text: OCR extracted text
            
        Returns:
            Dictionary containing clinical information
        """
        clinical_data = {}
        
        # Extract diagnosis
        diagnosis_patterns = [
            r'(?:Diagnosis|Dx|DIAGNOSIS)\s*[:\-]?\s*([A-Z][A-Za-z\s,]+)',
            r'(?:Impression|IMP)\s*[:\-]?\s*([A-Z][A-Za-z\s,]+)',
        ]
        
        for pattern in diagnosis_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                clinical_data['diagnosis'] = match.group(1).strip()
                break
        
        # Extract complaints
        complaint_patterns = [
            r'(?:Chief\s*Complaint|C\/C|CC|Complaint)\s*[:\-]?\s*([A-Za-z\s,]+)',
            r'(?:History|H\/O|HO)\s*[:\-]?\s*([A-Za-z\s,]+)',
        ]
        
        for pattern in complaint_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                clinical_data['complaints'] = match.group(1).strip()
                break
        
        return clinical_data

    def process_single_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Process a single prescription image and extract all data.
        
        Args:
            image_path: Path to the prescription image
            
        Returns:
            Dictionary containing all extracted data
        """
        result = {
            'file_name': image_path.name,
            'processed_at': datetime.now().isoformat(),
            'success': False,
            'raw_text': '',
            'patient_info': {},
            'medications': [],
            'clinical_data': {},
            'error': None
        }
        
        try:
            # Extract text
            raw_text = self.extract_text_from_image(image_path)
            if not raw_text:
                result['error'] = "Failed to extract text from image"
                return result
            
            result['raw_text'] = raw_text
            
            # Extract structured data
            result['patient_info'] = self.extract_patient_info(raw_text)
            result['medications'] = self.extract_medications(raw_text)
            result['clinical_data'] = self.extract_clinical_data(raw_text)
            
            result['success'] = True
            
        except Exception as e:
            result['error'] = str(e)
        
        return result

    def process_all_images(self) -> Dict[str, Any]:
        """
        Process all prescription images in the input directory.
        
        Returns:
            Dictionary containing results for all processed images
        """
        results = {
            'processed_at': datetime.now().isoformat(),
            'input_directory': str(self.input_dir),
            'output_directory': str(self.output_dir),
            'total_files': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'results': {}
        }
        
        # Find all image files
        image_files = []
        for ext in self.supported_extensions:
            image_files.extend(self.input_dir.glob(f'*{ext}'))
            image_files.extend(self.input_dir.glob(f'*{ext.upper()}'))
        
        results['total_files'] = len(image_files)
        
        print(f"Found {len(image_files)} image files to process...")
        
        # Process each image
        for image_path in image_files:
            print(f"Processing: {image_path.name}")
            
            result = self.process_single_image(image_path)
            results['results'][image_path.name] = result
            
            if result['success']:
                results['successful_extractions'] += 1
                print(f"  SUCCESS - Extracted {len(result['medications'])} medications")
            else:
                results['failed_extractions'] += 1
                print(f"  FAILED - {result['error']}")
            
            # Save individual result
            self.save_individual_result(image_path.name, result)
        
        # Save summary results
        self.save_summary_results(results)
        
        return results

    def save_individual_result(self, filename: str, result: Dict[str, Any]):
        """
        Save individual extraction result to JSON file.
        
        Args:
            filename: Original image filename
            result: Extraction result dictionary
        """
        try:
            output_filename = f"{Path(filename).stem}_extracted.json"
            output_path = self.output_dir / output_filename
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Error saving result for {filename}: {e}")

    def save_summary_results(self, results: Dict[str, Any]):
        """
        Save summary results to JSON file.
        
        Args:
            results: Summary results dictionary
        """
        try:
            summary_path = self.output_dir / "extraction_summary.json"
            
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Error saving summary results: {e}")

    def generate_report(self, results: Dict[str, Any]) -> str:
        """
        Generate a human-readable report of extraction results.
        
        Args:
            results: Results from process_all_images()
            
        Returns:
            Formatted report string
        """
        report = []
        report.append("="*60)
        report.append("PRESCRIPTION EXTRACTION REPORT")
        report.append("="*60)
        report.append(f"Processed At: {results['processed_at']}")
        report.append(f"Input Directory: {results['input_directory']}")
        report.append(f"Output Directory: {results['output_directory']}")
        report.append("")
        report.append(f"Total Files: {results['total_files']}")
        report.append(f"Successful Extractions: {results['successful_extractions']}")
        report.append(f"Failed Extractions: {results['failed_extractions']}")
        report.append(f"Success Rate: {(results['successful_extractions']/results['total_files']*100):.1f}%" if results['total_files'] > 0 else "Success Rate: 0%")
        report.append("")
        
        # Individual file results
        report.append("INDIVIDUAL FILE RESULTS:")
        report.append("-" * 40)
        
        for filename, result in results['results'].items():
            report.append(f"\nFile: {filename}")
            if result['success']:
                report.append("  Status: SUCCESS")
                report.append(f"  Medications Found: {len(result['medications'])}")
                report.append(f"  Patient Info Fields: {len(result['patient_info'])}")
                
                # Show key patient info
                if result['patient_info']:
                    report.append("  Key Patient Data:")
                    for key, value in result['patient_info'].items():
                        if value and key in ['patient_name', 'age', 'gender', 'doctor']:
                            report.append(f"    {key.title()}: {value}")
                
                # Show medications
                if result['medications']:
                    report.append("  Medications:")
                    for i, med in enumerate(result['medications'][:3], 1):  # Show first 3
                        report.append(f"    {i}. {med['name']} ({med['dosage']})")
                    if len(result['medications']) > 3:
                        report.append(f"    ... and {len(result['medications'])-3} more")
            else:
                report.append("  Status: FAILED")
                report.append(f"  Error: {result['error']}")
        
        return "\n".join(report)


def main():
    """
    Main function to run prescription extraction.
    """
    print("Starting Prescription Extraction...")
    
    # Initialize extractor
    extractor = PrescriptionExtractor()
    
    # Process all images
    results = extractor.process_all_images()
    
    # Generate and save report
    report = extractor.generate_report(results)
    print("\n" + report)
    
    # Save report to file
    report_path = extractor.output_dir / "extraction_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\nResults saved to: {extractor.output_dir}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()