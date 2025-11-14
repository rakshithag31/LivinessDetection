import React, { useState, useRef } from 'react';
import './ImageUpload.css';

interface ImageUploadProps {
  onError: (error: string) => void;
}

const ImageUpload: React.FC<ImageUploadProps> = ({ onError }) => {
  const [isUploading, setIsUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [previewImage, setPreviewImage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      onError('Please select a valid image file');
      return;
    }

    setIsUploading(true);
    setPreviewImage(URL.createObjectURL(file));

    // Simulate processing delay
    setTimeout(() => {
      setIsUploading(false);
      onError("We can't determine liveness from image. Try with live capture");
    }, 1000);
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  const onButtonClick = () => {
    fileInputRef.current?.click();
  };

  const resetUpload = () => {
    setPreviewImage(null);
    setIsUploading(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="image-upload-container">
      <div className="upload-header">
        <h3>📸 Upload Image Analysis</h3>
        <p>Upload a photo to check if it's a real person or fake</p>
      </div>

      <div
        className={`upload-area ${dragActive ? 'drag-active' : ''} ${previewImage ? 'has-preview' : ''}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleChange}
          className="file-input"
        />

        {previewImage ? (
          <div className="preview-container">
            <img src={previewImage} alt="Preview" className="preview-image" />
            <div className="preview-overlay">
              {isUploading ? (
                <div className="uploading-indicator">
                  <div className="spinner"></div>
                  <p>Analyzing image...</p>
                </div>
              ) : (
                <div className="preview-actions">
                  <button onClick={resetUpload} className="reset-btn">
                    Upload Different Image
                  </button>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="upload-content">
            <div className="upload-icon">
              📁
            </div>
            <h4>Drop your image here</h4>
            <p>or</p>
            <button onClick={onButtonClick} className="upload-btn">
              Choose File
            </button>
            <p className="upload-hint">
              Supports JPG, PNG, GIF up to 10MB
            </p>
          </div>
        )}
      </div>
    </div>
  );
};

export default ImageUpload;