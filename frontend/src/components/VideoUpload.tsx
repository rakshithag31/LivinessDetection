import React, { useState, useRef } from 'react';
import './VideoUpload.css';

interface VideoUploadProps {
  onError: (error: string) => void;
}

const VideoUpload: React.FC<VideoUploadProps> = ({ onError }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [progress, setProgress] = useState<string>('');
  
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      // Check file type
      if (!file.type.startsWith('video/')) {
        onError('Please select a valid video file');
        return;
      }
      
      // Check file size (max 50MB)
      if (file.size > 50 * 1024 * 1024) {
        onError('Video file is too large. Please select a file smaller than 50MB');
        return;
      }
      
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      onError(''); // Clear any previous errors
    }
  };

  const handleButtonClick = () => {
    fileInputRef.current?.click();
  };

  const resetUpload = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setProgress('');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    onError('');
  };

  const analyzeVideo = async () => {
    if (!selectedFile) return;
    
    setIsAnalyzing(true);
    setProgress('Processing video...');
    
    // Simulate processing delay
    setTimeout(() => {
      setIsAnalyzing(false);
      setProgress('');
      onError("We can't determine liveness from video. Try with live capture");
    }, 2000);
  };


  return (
    <div className="video-upload">
      <div className="upload-section">
        <div className="upload-area">
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            onChange={handleFileSelect}
            style={{ display: 'none' }}
          />
          
          {!selectedFile ? (
            <div className="upload-prompt">
              <div className="upload-icon">🎥</div>
              <h3>Upload Video for Analysis</h3>
              <p>Select a video file to analyze for liveness detection</p>
              <button onClick={handleButtonClick} className="upload-btn">
                Choose Video File
              </button>
              <div className="file-info">
                <p>Supported formats: MP4, AVI, MOV, WebM</p>
                <p>Maximum file size: 50MB</p>
              </div>
            </div>
          ) : (
            <div className="file-preview">
              <div className="preview-header">
                <h3>Selected Video</h3>
                <button onClick={resetUpload} className="reset-btn">
                  Remove
                </button>
              </div>
              
              <div className="video-preview">
                <video
                  ref={videoRef}
                  src={previewUrl || undefined}
                  controls
                  style={{ width: '100%', maxHeight: '300px' }}
                  onLoadedMetadata={() => {
                    if (videoRef.current) {
                      videoRef.current.currentTime = 0;
                    }
                  }}
                />
              </div>
              
              <div className="file-details">
                <p><strong>File:</strong> {selectedFile.name}</p>
                <p><strong>Size:</strong> {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</p>
                <p><strong>Type:</strong> {selectedFile.type}</p>
              </div>
              
              <div className="preview-actions">
                <button 
                  onClick={analyzeVideo} 
                  className="analyze-btn"
                  disabled={isAnalyzing}
                >
                  {isAnalyzing ? 'Analyzing...' : 'Analyze Video'}
                </button>
              </div>
            </div>
          )}
        </div>
        
        {isAnalyzing && (
          <div className="progress-section">
            <div className="progress-bar">
              <div className="progress-fill"></div>
            </div>
            <p className="progress-text">{progress}</p>
          </div>
        )}
      </div>
    </div>
  );
};

export default VideoUpload;
