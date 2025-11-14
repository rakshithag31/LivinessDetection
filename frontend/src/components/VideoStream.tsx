import React, { forwardRef } from 'react';
import './VideoStream.css';

interface VideoStreamProps {
  canvasRef: React.RefObject<HTMLCanvasElement>;
  isTestRunning: boolean;
}

const VideoStream = forwardRef<HTMLVideoElement, VideoStreamProps>(
  ({ canvasRef, isTestRunning }, ref) => {
    return (
      <div className="video-stream">
        <div className="video-container">
          <video
            ref={ref}
            autoPlay
            muted
            playsInline
            className="video-element"
          />
          <canvas
            ref={canvasRef}
            className="overlay-canvas"
          />
          {isTestRunning && (
            <div className="detection-indicator">
              <div className="pulse-ring"></div>
              <div className="pulse-ring delay-1"></div>
              <div className="pulse-ring delay-2"></div>
            </div>
          )}
        </div>
      </div>
    );
  }
);

VideoStream.displayName = 'VideoStream';

export default VideoStream;
