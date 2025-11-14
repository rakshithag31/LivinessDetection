export interface LivenessTest {
  success: boolean;
  actionsRequired: string[];
  actionsPerformed: string[];
  notes?: string;
  timestamp: string;
}

export interface FaceDetection {
  detection: any;
  landmarks: any;
}

export interface ActionConfig {
  name: string;
  displayName: string;
  timeout: number;
  threshold: number;
}

export type LivenessAction = 
  | 'turn_left'
  | 'turn_right' 
  | 'look_up'
  | 'look_down'
  | 'blink';

export interface TestProgress {
  currentAction: LivenessAction | null;
  progress: string;
  completedActions: LivenessAction[];
}
