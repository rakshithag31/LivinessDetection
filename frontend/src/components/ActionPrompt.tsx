import React from 'react';
import './ActionPrompt.css';

interface ActionPromptProps {
  action: string;
  progress: string;
}

const ActionPrompt: React.FC<ActionPromptProps> = ({ action, progress }) => {
  return (
    <div className="action-prompt">
      <div className="action-icon">
        {action.includes('LEFT') && '👈'}
        {action.includes('RIGHT') && '👉'}
        {action.includes('UP') && '👆'}
        {action.includes('DOWN') && '👇'}
        {action.includes('Blink') && '👁️'}
      </div>
      <h3 className="action-title">{action}</h3>
      <p className="action-progress">{progress}</p>
    </div>
  );
};

export default ActionPrompt;
