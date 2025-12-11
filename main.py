import cv2
import torch
import numpy as np
from gtts import gTTS
import os
import time
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.torch_utils import select_device

class BlindAssistSystem:
    def __init__(self, weights='yolov7.pt', conf_thres=0.5, img_size=640):
        # Initialize device (CPU or GPU)
        self.device = select_device('') 
        self.half = self.device.type != 'cpu'  # half precision only supported on CUDA

        # Load the YOLOv7 Model
        self.model = attempt_load(weights, map_location=self.device)
        self.stride = int(self.model.stride.max())
        self.img_size = img_size
        self.conf_thres = conf_thres
        
        # Classes from COCO dataset
        self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names

        # Text to Speech Engine State
        self.last_speech_time = 0
        self.speech_cooldown = 5.0 # Seconds between voice alerts

    def get_object_counts(self, det):
        """
        Logic for 'Counting Objects' as described in Section IV of the paper.
        """
        counts = {}
        if len(det):
            for *xyxy, conf, cls in det:
                label = f'{self.names[int(cls)]}'
                # Increment count for this label
                counts[label] = counts.get(label, 0) + 1
        return counts

    def generate_voice_feedback(self, counts):
        """
        Implements the 'Text To Speech' logic (Section IV-G).
        Uses gTTS to convert the count string to audio.
        """
        current_time = time.time()
        
        # Only speak if cooldown has passed and objects were detected
        if (current_time - self.last_speech_time > self.speech_cooldown) and counts:
            # Construct the sentence, e.g., "I see 1 person and 2 chairs"
            text_parts = [f"{count} {label}" for label, count in counts.items()]
            text = "I see " + ", ".join(text_parts)
            
            print(f"Speaking: {text}")
            
            # Use Google Text-to-Speech API
            tts = gTTS(text=text, lang='en')
            tts.save("feedback.mp3")
            
            # Play the audio (Cross-platform command)
            if os.name == 'nt': # Windows
                os.system("start feedback.mp3")
            else: # Linux/Mac
                os.system("mpg321 feedback.mp3")
                
            self.last_speech_time = current_time

    def process_frame(self, source='0'):
        # Webcam Capture
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # Preprocess image for YOLO
            img = cv2.resize(frame, (self.img_size, self.img_size))
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
            img = np.ascontiguousarray(img)
            img = torch.from_numpy(img).to(self.device)
            img = img.float() / 255.0  # 0 - 255 to 0.0 - 1.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            # Inference
            pred = self.model(img)[0]
            
            # Apply NMS
            pred = non_max_suppression(pred, self.conf_thres, 0.45)

            # Process Detections
            for i, det in enumerate(pred):
                if len(det):
                    # Rescale boxes from img_size to frame size
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()
                    
                    # --- COUNTING LOGIC START ---
                    object_counts = self.get_object_counts(det)
                    # --- COUNTING LOGIC END ---

                    # --- VOICE FEEDBACK START ---
                    self.generate_voice_feedback(object_counts)
                    # --- VOICE FEEDBACK END ---

                    # Draw boxes (Visualization)
                    for *xyxy, conf, cls in reversed(det):
                        label = f'{self.names[int(cls)]} {conf:.2f}'
                        p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
                        cv2.rectangle(frame, p1, p2, (255,0,0), 3)
                        cv2.putText(frame, label, (p1[0], p1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

            cv2.imshow('Blind Assistance System', frame)
            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    assistant = BlindAssistSystem()
    assistant.process_frame()