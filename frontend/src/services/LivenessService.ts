import { LivenessTest, LivenessAction } from '../types/LivenessTest';

export interface WebSocketMessage {
  type: string;
  [key: string]: any;
}

export interface TestProgress {
  currentAction: LivenessAction | null;
  progress: string;
  completedActions: LivenessAction[];
  isTestRunning: boolean;
}

export class LivenessService {
  private ws: WebSocket | null = null;
  private clientId: string;
  private onMessageCallback: ((message: WebSocketMessage) => void) | null = null;
  private onProgressCallback: ((progress: TestProgress) => void) | null = null;
  private onResultCallback: ((result: LivenessTest) => void) | null = null;

  constructor() {
    this.clientId = this.generateClientId();
  }

  private generateClientId(): string {
    return 'client_' + Math.random().toString(36).substr(2, 9);
  }

  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      try {
        this.ws = new WebSocket(`ws://localhost:8000/ws/${this.clientId}`);
        
        this.ws.onopen = () => {
          console.log('WebSocket connected');
          resolve();
        };
        
        this.ws.onmessage = (event) => {
          const message: WebSocketMessage = JSON.parse(event.data);
          this.handleMessage(message);
        };
        
        this.ws.onerror = (error) => {
          console.error('WebSocket error:', error);
          reject(error);
        };
        
        this.ws.onclose = () => {
          console.log('WebSocket disconnected');
        };
      } catch (error) {
        reject(error);
      }
    });
  }

  disconnect(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  private handleMessage(message: WebSocketMessage): void {
    console.log('Received message:', message);
    
    if (this.onMessageCallback) {
      this.onMessageCallback(message);
    }

    switch (message.type) {
      case 'test_started':
        this.onProgressCallback?.({
          currentAction: null,
          progress: 'Test started! Get ready...',
          completedActions: [],
          isTestRunning: true
        });
        break;
        
      case 'next_action':
        this.onProgressCallback?.({
          currentAction: message.action,
          progress: `Action ${message.progress}: ${this.getActionDisplayName(message.action)}`,
          completedActions: [],
          isTestRunning: true
        });
        break;
        
      case 'action_completed':
        this.onProgressCallback?.({
          currentAction: null,
          progress: `${this.getActionDisplayName(message.action)} completed!`,
          completedActions: [],
          isTestRunning: true
        });
        break;
        
      case 'action_reminder':
        const remainingTime = message.remaining_time ? ` (${Math.round(message.remaining_time)}s left)` : '';
        this.onProgressCallback?.({
          currentAction: message.action,
          progress: `Please ${this.getActionDisplayName(message.action).toLowerCase()}${remainingTime}`,
          completedActions: [],
          isTestRunning: true
        });
        break;
        
      case 'test_completed':
        const result: LivenessTest = {
          success: message.success,
          actionsRequired: message.actions_performed,
          actionsPerformed: message.actions_performed,
          timestamp: new Date().toISOString()
        };
        this.onResultCallback?.(result);
        this.onProgressCallback?.({
          currentAction: null,
          progress: 'Test completed successfully!',
          completedActions: message.actions_performed,
          isTestRunning: false
        });
        break;
        
      case 'test_failed':
        const failedResult: LivenessTest = {
          success: false,
          actionsRequired: [],
          actionsPerformed: message.actions_performed || [],
          notes: message.reason,
          timestamp: new Date().toISOString()
        };
        this.onResultCallback?.(failedResult);
        this.onProgressCallback?.({
          currentAction: null,
          progress: `Test failed: ${message.reason}`,
          completedActions: message.actions_performed || [],
          isTestRunning: false
        });
        break;
        
      case 'no_face':
        this.onProgressCallback?.({
          currentAction: null,
          progress: 'No face detected. Please position your face in the camera.',
          completedActions: [],
          isTestRunning: true
        });
        break;
    }
  }

  startTest(actions: LivenessAction[] = ['turn_left', 'turn_right', 'look_up', 'look_down', 'blink']): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({
        type: 'start_test',
        actions: actions
      }));
    }
  }

  stopTest(): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({
        type: 'stop_test'
      }));
    }
  }

  sendFrame(imageData: string): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({
        type: 'frame',
        image_data: imageData
      }));
    }
  }

  setMessageCallback(callback: (message: WebSocketMessage) => void): void {
    this.onMessageCallback = callback;
  }

  setProgressCallback(callback: (progress: TestProgress) => void): void {
    this.onProgressCallback = callback;
  }

  setResultCallback(callback: (result: LivenessTest) => void): void {
    this.onResultCallback = callback;
  }

  private getActionDisplayName(action: LivenessAction): string {
    const actionNames: Record<LivenessAction, string> = {
      turn_left: 'Turn Head LEFT',
      turn_right: 'Turn Head RIGHT',
      look_up: 'Look UP',
      look_down: 'Look DOWN',
      blink: 'Blink Once'
    };
    return actionNames[action];
  }
}
