import React from 'react';
import './TestControls.css';

interface TestControlsProps {
  isTestRunning: boolean;
  onStartTest: () => void;
  onResetTest: () => void;
}

const TestControls: React.FC<TestControlsProps> = ({
  isTestRunning,
  onStartTest,
  onResetTest
}) => {
  return (
    <div className="test-controls">
      <button
        className={`control-btn start-btn ${isTestRunning ? 'disabled' : ''}`}
        onClick={onStartTest}
        disabled={isTestRunning}
      >
        {isTestRunning ? 'Test Running...' : 'Start Liveness Test'}
      </button>
      
      <button
        className="control-btn reset-btn"
        onClick={onResetTest}
      >
        Reset Test
      </button>
    </div>
  );
};

export default TestControls;
