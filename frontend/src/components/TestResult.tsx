import React from 'react';
import { LivenessTest } from '../types/LivenessTest';
import './TestResult.css';

interface TestResultProps {
  result: LivenessTest;
}

const TestResult: React.FC<TestResultProps> = ({ result }) => {
  return (
    <div className={`test-result ${result.success ? 'success' : 'failure'}`}>
      <div className="result-icon">
        {result.success ? '✅' : '❌'}
      </div>
      <div className="result-content">
        <h3 className="result-title">
          {result.success ? 'Liveness Confirmed!' : 'Liveness Failed'}
        </h3>
        <p className="result-message">
          {result.success 
            ? 'You have successfully completed the liveness test. You are verified as a real person.'
            : 'The liveness test failed. Please try again.'
          }
        </p>
        
        <div className="result-details">
          <div className="actions-section">
            <h4>Actions Required:</h4>
            <ul>
              {result.actionsRequired.map((action, index) => (
                <li key={index} className={result.actionsPerformed.includes(action) ? 'completed' : 'failed'}>
                  {action.replace('_', ' ').toUpperCase()}
                </li>
              ))}
            </ul>
          </div>
          
          {result.notes && (
            <div className="notes-section">
              <h4>Notes:</h4>
              <p>{result.notes}</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default TestResult;
