import React from 'react';
import './AnalysisResult.css';

interface AnalysisResultProps {
  result: {
    success: boolean;
    is_real: boolean;
    confidence: number;
    face_detected: boolean;
    analysis_details: any;
    error?: string;
  };
}

const AnalysisResult: React.FC<AnalysisResultProps> = ({ result }) => {
  if (!result.success) {
    return (
      <div className="analysis-result error">
        <div className="result-icon">❌</div>
        <h3>Analysis Failed</h3>
        <p>{result.error || 'Unknown error occurred'}</p>
      </div>
    );
  }

  if (!result.face_detected) {
    return (
      <div className="analysis-result warning">
        <div className="result-icon">⚠️</div>
        <h3>No Face Detected</h3>
        <p>Please upload an image with a clear face visible</p>
      </div>
    );
  }

  const confidencePercentage = Math.round(result.confidence * 100);
  const isReal = result.is_real;

  return (
    <div className={`analysis-result ${isReal ? 'success' : 'failure'}`}>
      <div className="result-header">
        <div className="result-icon">
          {isReal ? '✅' : '❌'}
        </div>
        <div className="result-title">
          <h3>{isReal ? 'Real Person Detected!' : 'Fake/Artificial Detected!'}</h3>
          <p className="confidence">
            Confidence: {confidencePercentage}%
          </p>
        </div>
      </div>

      <div className="result-details">
        <div className="confidence-bar">
          <div className="confidence-label">Liveness Score</div>
          <div className="confidence-track">
            <div 
              className={`confidence-fill ${isReal ? 'real' : 'fake'}`}
              style={{ width: `${confidencePercentage}%` }}
            ></div>
          </div>
          <div className="confidence-value">{confidencePercentage}%</div>
        </div>

        <div className="analysis-breakdown">
          <h4>Analysis Details</h4>
          <div className="breakdown-grid">
            <div className="breakdown-item">
              <span className="label">Eye Aspect Ratio:</span>
              <span className="value">
                {result.analysis_details?.eye_aspect_ratio?.toFixed(3) || 'N/A'}
              </span>
            </div>
            <div className="breakdown-item">
              <span className="label">Face Symmetry:</span>
              <span className="value">
                {result.analysis_details?.symmetry_score ? 
                  `${Math.round(result.analysis_details.symmetry_score * 100)}%` : 'N/A'}
              </span>
            </div>
            <div className="breakdown-item">
              <span className="label">Face Width:</span>
              <span className="value">
                {result.analysis_details?.face_width?.toFixed(3) || 'N/A'}
              </span>
            </div>
            <div className="breakdown-item">
              <span className="label">Face Height:</span>
              <span className="value">
                {result.analysis_details?.face_height?.toFixed(3) || 'N/A'}
              </span>
            </div>
          </div>
        </div>

        <div className="result-summary">
          <p>
            {isReal 
              ? 'The analysis indicates this appears to be a real person based on facial geometry, symmetry, and other liveness indicators.'
              : 'The analysis suggests this may be a fake or artificial image based on detected inconsistencies in facial features.'
            }
          </p>
        </div>
      </div>
    </div>
  );
};

export default AnalysisResult;
