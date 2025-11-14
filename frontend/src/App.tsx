import React, { useState } from 'react';
import LivenessDetector from './components/LivenessDetector';
import ImageUpload from './components/ImageUpload';
import VideoUpload from './components/VideoUpload';
import AnalysisResult from './components/AnalysisResult';
import './App.css';

type TabType = 'live' | 'upload' | 'video';

function App() {
  const [activeTab, setActiveTab] = useState<TabType>('live');
  const [uploadResult, setUploadResult] = useState<any>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const handleUploadAnalysis = (result: any) => {
    setUploadResult(result);
    setUploadError(null);
  };

  const handleUploadError = (error: string) => {
    setUploadError(error);
    setUploadResult(null);
  };

  return (
    <div className="app">
      <header className="app-header">
        <h1>🔍 Face Liveness Detection</h1>
        <p>Advanced AI-powered face verification system</p>
      </header>
      
      <div className="app-tabs">
        <button 
          className={`tab-button ${activeTab === 'live' ? 'active' : ''}`}
          onClick={() => setActiveTab('live')}
        >
          📹 Live Detection
        </button>
        <button 
          className={`tab-button ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => setActiveTab('upload')}
        >
          📸 Image Upload
        </button>
        <button 
          className={`tab-button ${activeTab === 'video' ? 'active' : ''}`}
          onClick={() => setActiveTab('video')}
        >
          🎥 Video Upload
        </button>
      </div>

      <main className="app-main">
        {activeTab === 'live' ? (
          <div className="tab-content">
            <div className="tab-description">
              <h2>Real-time Liveness Detection</h2>
              <p>Follow the instructions to prove you're a real person. Complete all 5 actions:</p>
              <ul className="action-list">
                <li>👈 Turn head LEFT</li>
                <li>👉 Turn head RIGHT</li>
                <li>👆 Look UP</li>
                <li>👇 Look DOWN</li>
                <li>👁️ Blink once</li>
              </ul>
            </div>
            <LivenessDetector />
          </div>
        ) : activeTab === 'upload' ? (
          <div className="tab-content">
            <div className="tab-description">
              <h2>Image Analysis</h2>
              <p>Upload a photo to analyze if it's a real person or fake. Our AI will examine facial geometry, symmetry, and other liveness indicators.</p>
            </div>
            <ImageUpload 
              onAnalysisComplete={handleUploadAnalysis}
              onError={handleUploadError}
            />
            {uploadError && (
              <div className="error-message">
                <h3>Error</h3>
                <p>{uploadError}</p>
              </div>
            )}
            {uploadResult && (
              <AnalysisResult result={uploadResult} />
            )}
          </div>
        ) : (
          <div className="tab-content">
            <div className="tab-description">
              <h2>Video Analysis</h2>
              <p>Upload a video to analyze multiple frames for liveness detection. Our AI will examine facial movements, expressions, and other dynamic liveness indicators across the video timeline.</p>
            </div>
            <VideoUpload 
              onAnalysisComplete={handleUploadAnalysis}
              onError={handleUploadError}
            />
            {uploadError && (
              <div className="error-message">
                <h3>Error</h3>
                <p>{uploadError}</p>
              </div>
            )}
            {uploadResult && (
              <AnalysisResult result={uploadResult} />
            )}
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
