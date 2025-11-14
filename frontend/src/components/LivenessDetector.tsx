import React, { useState, useEffect, useRef, useCallback } from 'react';
import { LivenessService, TestProgress } from '../services/LivenessService';
import { VideoCaptureService } from '../services/VideoCaptureService';
import { LivenessTest } from '../types/LivenessTest';
import VideoStream from './VideoStream';
import ActionPrompt from './ActionPrompt';
import TestControls from './TestControls';
import TestResult from './TestResult';
import LoadingSpinner from './LoadingSpinner';
import './LivenessDetector.css';

const LivenessDetector: React.FC = () => {
  const [isLoading, setIsLoading] = useState(true);
  const [isTestRunning, setIsTestRunning] = useState(false);
  const [testResult, setTestResult] = useState<LivenessTest | null>(null);
  const [currentAction, setCurrentAction] = useState<string | null>(null);
  const [progress, setProgress] = useState<string>('Initializing...');
  
  const livenessService = useRef<LivenessService | null>(null);
  const videoCaptureService = useRef<VideoCaptureService | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const initializeServices = useCallback(async () => {
    try {
      setProgress('Connecting to backend...');
      
      // Initialize services
      livenessService.current = new LivenessService();
      videoCaptureService.current = new VideoCaptureService();
      
      // Connect to WebSocket
      await livenessService.current.connect();
      
      setProgress('Starting camera...');
      
      // Initialize video capture
      await videoCaptureService.current.initialize(videoRef.current!, canvasRef.current!);
      
      // Set up callbacks
      livenessService.current.setProgressCallback((testProgress: TestProgress) => {
        setCurrentAction(testProgress.currentAction);
        setProgress(testProgress.progress);
        setIsTestRunning(testProgress.isTestRunning);
      });
      
      livenessService.current.setResultCallback((result: LivenessTest) => {
        setTestResult(result);
        setIsTestRunning(false);
      });
      
      setIsLoading(false);
      setProgress('Ready to start test');
    } catch (err) { 
      setIsLoading(false);
    }
  }, []);

  const startTest = useCallback(async () => {
    if (!livenessService.current || !videoCaptureService.current) return;
    
    setIsTestRunning(true);
    setTestResult(null);
    
    try {
      // Start video capture
      videoCaptureService.current.startCapture((imageData: string) => {
        livenessService.current?.sendFrame(imageData);
      });
      
      // Start liveness test
      livenessService.current.startTest();
    } catch (err) {
      setIsTestRunning(false);
    }
  }, []);

  const resetTest = useCallback(() => {
    if (videoCaptureService.current) {
      videoCaptureService.current.stopCapture();
    }
    
    if (livenessService.current) {
      livenessService.current.stopTest();
    }
    
    setIsTestRunning(false);
    setTestResult(null);
    setCurrentAction(null);
    setProgress('Ready to start test');
  }, []);

  useEffect(() => {
    initializeServices();
    
    return () => {
      if (videoCaptureService.current) {
        videoCaptureService.current.cleanup();
      }
      if (livenessService.current) {
        livenessService.current.disconnect();
      }
    };
  }, [initializeServices]);

  if (isLoading) {
    return (
      <div className="liveness-detector">
        <div className="loading-container">
          <LoadingSpinner />
          <p className="loading-text">{progress}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="liveness-detector">
      <div className="detector-content">
        <div className="video-section">
          <VideoStream 
            ref={videoRef}
            canvasRef={canvasRef}
            isTestRunning={isTestRunning}
          />
          
          {currentAction && (
            <ActionPrompt 
              action={currentAction}
              progress={progress}
            />
          )}
        </div>

        <div className="controls-section">
          <TestControls
            isTestRunning={isTestRunning}
            onStartTest={startTest}
            onResetTest={resetTest}
          />

          {testResult && (
            <TestResult result={testResult} />
          )}
        </div>
      </div>
    </div>
  );
};

export default LivenessDetector;
