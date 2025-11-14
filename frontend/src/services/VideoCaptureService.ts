export class VideoCaptureService {
  private videoElement: HTMLVideoElement | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private stream: MediaStream | null = null;
  private isCapturing = false;
  private captureInterval: number | null = null;

  async initialize(videoElement: HTMLVideoElement, canvasElement: HTMLCanvasElement): Promise<void> {
    this.videoElement = videoElement;
    this.canvas = canvasElement;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera not supported in this browser');
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user' },
        audio: false
      });
      
      this.videoElement.srcObject = this.stream;
      
      return new Promise((resolve, reject) => {
        this.videoElement!.onloadedmetadata = () => {
          this.videoElement!.play().then(resolve).catch(reject);
        };
        this.videoElement!.onerror = reject;
      });
    } catch (error) {
      throw new Error(`Failed to start camera: ${error}`);
    }
  }

  startCapture(onFrameCallback: (imageData: string) => void): void {
    if (!this.videoElement || !this.canvas) {
      throw new Error('Video capture not initialized');
    }

    this.isCapturing = true;
    this.captureInterval = window.setInterval(() => {
      this.captureFrame(onFrameCallback);
    }, 100); // Capture every 100ms
  }

  stopCapture(): void {
    this.isCapturing = false;
    if (this.captureInterval) {
      clearInterval(this.captureInterval);
      this.captureInterval = null;
    }
  }

  private captureFrame(onFrameCallback: (imageData: string) => void): void {
    if (!this.videoElement || !this.canvas || !this.isCapturing) {
      return;
    }

    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    // Set canvas size to match video
    this.canvas.width = this.videoElement.videoWidth;
    this.canvas.height = this.videoElement.videoHeight;

    // Draw video frame to canvas
    ctx.drawImage(this.videoElement, 0, 0, this.canvas.width, this.canvas.height);

    // Convert canvas to base64 image
    const imageData = this.canvas.toDataURL('image/jpeg', 0.8);
    
    // Extract base64 data (remove data:image/jpeg;base64, prefix)
    const base64Data = imageData.split(',')[1];
    
    onFrameCallback(base64Data);
  }

  cleanup(): void {
    this.stopCapture();
    
    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }
    
    if (this.videoElement) {
      this.videoElement.srcObject = null;
    }
  }

  getVideoElement(): HTMLVideoElement | null {
    return this.videoElement;
  }

  getCanvas(): HTMLCanvasElement | null {
    return this.canvas;
  }
}
