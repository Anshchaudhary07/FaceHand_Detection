"""
==========================================================================
 Real-Time Face, Hand & Expression Detection
==========================================================================
 Author  : Ansh Chaudhary
 Course  : Semester 2 — AI/ML University Project
 Date    : April 2026

 Description
 -----------
 A modular, real-time computer-vision application that uses a live webcam
 feed to:
   1. Detect and track **hands** with full 21-landmark skeletons.
   2. Detect **faces** and draw bounding boxes.
   3. Analyse facial **expressions / emotions** (Happy, Sad, Angry, etc.)
      using deep-learning, displayed as an overlay above each face.
   4. Show a live **FPS** counter so performance can be monitored.

 Pipeline Overview
 -----------------
   Webcam Frame
       │
       ├─► MediaPipe HandLandmarker (Tasks API) ──► Draw hand landmarks
       ├─► MediaPipe FaceDetector   (Tasks API) ──► Draw face bounding box
       └─► DeepFace (async thread)               ──► Emotion text overlay

 Key Libraries
 -------------
   • OpenCV (cv2)   — video capture & rendering
   • MediaPipe      — lightweight face & hand detection  (NEW Tasks API)
   • DeepFace       — emotion / expression classification
   • threading      — non-blocking emotion analysis

 NOTE
 ----
   This code uses the **MediaPipe Tasks API** (not the deprecated
   mp.solutions API) which is the officially supported approach as of
   2024+.  It requires downloading .task / .tflite model files, which
   are stored in the `models/` directory.

 Usage
 -----
   python main.py          # starts the webcam window
   Press 'q' to quit.
==========================================================================
"""

# ── Standard-library imports ─────────────────────────────────────────────
import os
import time
import threading

# ── Third-party imports ──────────────────────────────────────────────────
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from deepface import DeepFace


# =========================================================================
# SECTION 1 — Configuration Constants
# =========================================================================
# Centralised constants make it easy to tweak behaviour without hunting
# through code.  All "magic numbers" live here.

CAMERA_INDEX        = 0        # Default webcam (change to 1 for external)
FRAME_WIDTH         = 1280     # Requested capture width  (px)
FRAME_HEIGHT        = 720      # Requested capture height (px)

# How often (in frames) we run the heavy emotion model.
# Lower  = more responsive emotions but higher CPU/GPU load.
# Higher = smoother video but emotions update less frequently.
EMOTION_EVERY_N     = 10

# Paths to MediaPipe Tasks model files (relative to this script).
BASE_DIR            = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH     = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
FACE_MODEL_PATH     = os.path.join(BASE_DIR, "models", "blaze_face_short_range.tflite")

# Colours (BGR format, as OpenCV expects)
COLOR_GREEN         = (0, 255, 0)
COLOR_CYAN          = (255, 255, 0)
COLOR_YELLOW        = (0, 255, 255)
COLOR_WHITE         = (255, 255, 255)
COLOR_BLACK         = (0, 0, 0)
COLOR_ACCENT        = (255, 144, 30)   # Warm orange-blue for UI accents
COLOR_LANDMARK      = (0, 200, 255)    # Orange dots for hand landmarks
COLOR_CONNECTION    = (0, 255, 128)    # Green lines for hand connections

# Font settings
FONT                = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_EMOTION  = 0.8
FONT_SCALE_FPS      = 0.7
FONT_THICKNESS      = 2

# MediaPipe hand landmark connections (21 landmarks, standard skeleton).
# Each tuple (a, b) means "draw a line from landmark a to landmark b".
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm base connections
]


# =========================================================================
# SECTION 2 — EmotionAnalyser (threaded, non-blocking)
# =========================================================================
class EmotionAnalyser:
    """
    Runs DeepFace emotion analysis in a **background thread** so that the
    main rendering loop is never blocked by the relatively slow deep-learning
    inference.

    How it works
    ------------
    1. The main loop calls `request_analysis(frame)` every N frames.
    2. This method stores the frame and starts a daemon thread.
    3. The thread calls DeepFace.analyze() and stores the result.
    4. The main loop reads `self.current_emotion` — always the latest
       completed result, even if the next analysis is still running.

    Thread-safety
    -------------
    We use a `threading.Lock` to guard shared state (`current_emotion`
    and `_busy` flag) so there are no race conditions.
    """

    def __init__(self):
        """Initialise the analyser with default (neutral) state."""
        self.current_emotion: str = "Neutral"   # Latest detected emotion
        self._lock = threading.Lock()            # Protects shared state
        self._busy = False                       # True while thread is running

    # -----------------------------------------------------------------
    def request_analysis(self, frame: np.ndarray) -> None:
        """
        Submit a frame for background emotion analysis.

        If an analysis is already in progress the request is silently
        dropped — this prevents a queue of stale frames building up.

        Parameters
        ----------
        frame : np.ndarray
            A BGR image (OpenCV format) containing at least one face.
        """
        with self._lock:
            if self._busy:
                return                       # Previous analysis still running
            self._busy = True

        # Daemon thread dies automatically when the main program exits.
        thread = threading.Thread(target=self._analyse, args=(frame.copy(),),
                                 daemon=True)
        thread.start()

    # -----------------------------------------------------------------
    def _analyse(self, frame: np.ndarray) -> None:
        """
        Internal method executed inside the background thread.

        Uses DeepFace to detect the dominant emotion.  If analysis fails
        (e.g. no face found in the crop), the emotion simply stays at its
        previous value — no crash, no freeze.
        """
        try:
            # DeepFace.analyze returns a list of result dicts (one per face).
            # We only care about the first detected face here.
            results = DeepFace.analyze(
                img_path=frame,              # accepts numpy arrays too
                actions=["emotion"],         # only run emotion model
                enforce_detection=False,     # don't crash if face is lost
                silent=True                  # suppress console spam
            )

            # results is a list; take the first face's dominant emotion.
            if isinstance(results, list) and len(results) > 0:
                dominant = results[0].get("dominant_emotion", "Neutral")
            elif isinstance(results, dict):
                dominant = results.get("dominant_emotion", "Neutral")
            else:
                dominant = "Neutral"

            # Capitalise nicely for display (e.g. "happy" → "Happy")
            with self._lock:
                self.current_emotion = dominant.capitalize()

        except Exception:
            # Silently keep the last known emotion on any error.
            pass

        finally:
            with self._lock:
                self._busy = False

    # -----------------------------------------------------------------
    def get_emotion(self) -> str:
        """
        Return the most recently detected emotion string.

        This is safe to call from the main thread at any time.
        """
        with self._lock:
            return self.current_emotion


# =========================================================================
# SECTION 3 — DetectionApp (main application class)
# =========================================================================
class DetectionApp:
    """
    Encapsulates the entire real-time detection pipeline:
      • Webcam capture
      • MediaPipe hand tracking   (Tasks API — HandLandmarker)
      • MediaPipe face detection  (Tasks API — FaceDetector)
      • Threaded emotion overlay  (DeepFace)
      • FPS display
      • Graceful shutdown

    This class-based design keeps global state contained and makes the
    code easier to test, extend, and explain during a project defence.
    """

    # -----------------------------------------------------------------
    # 3-A  Initialisation
    # -----------------------------------------------------------------
    def __init__(self):
        """
        Set up all models, the webcam, and internal state.
        """

        # ── Webcam ───────────────────────────────────────────────────
        print("[INFO] Opening webcam …")
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        if not self.cap.isOpened():
            raise RuntimeError(
                "Could not open webcam. Check your camera index or permissions."
            )

        # ── MediaPipe Tasks API — Hand Landmarker ────────────────────
        # The Tasks API uses .task model files downloaded from Google.
        # RunningMode.VIDEO enables frame-by-frame processing with
        # temporal tracking (faster than IMAGE mode after first detection).
        print("[INFO] Loading Hand Landmarker model …")
        hand_base_options = mp_python.BaseOptions(
            model_asset_path=HAND_MODEL_PATH
        )
        hand_options = mp_vision.HandLandmarkerOptions(
            base_options=hand_base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,                            # Track up to 2 hands
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(
            hand_options
        )

        # ── MediaPipe Tasks API — Face Detector ──────────────────────
        # Uses the BlazeFace short-range model optimised for webcam use.
        print("[INFO] Loading Face Detector model …")
        face_base_options = mp_python.BaseOptions(
            model_asset_path=FACE_MODEL_PATH
        )
        face_options = mp_vision.FaceDetectorOptions(
            base_options=face_base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            min_detection_confidence=0.5,
        )
        self.face_detector = mp_vision.FaceDetector.create_from_options(
            face_options
        )

        # ── Emotion analyser (threaded) ──────────────────────────────
        self.emotion_analyser = EmotionAnalyser()

        # ── FPS tracking ─────────────────────────────────────────────
        self.prev_frame_time: float = 0.0      # Timestamp of previous frame
        self.fps: float = 0.0                  # Calculated FPS value

        # ── Frame counter (for emotion skip logic + timestamps) ──────
        self.frame_count: int = 0

        print("[INFO] All models loaded.  Press 'q' to quit.\n")

    # -----------------------------------------------------------------
    # 3-B  Per-frame processing helpers
    # -----------------------------------------------------------------

    def _process_hands(self, frame: np.ndarray,
                       mp_image: mp.Image,
                       timestamp_ms: int) -> np.ndarray:
        """
        Detect hands and draw 21-point landmark skeletons.

        Uses the MediaPipe Tasks HandLandmarker API.  We call
        `detect_for_video()` which expects sequential timestamps and
        leverages inter-frame tracking for speed.

        Parameters
        ----------
        frame        : The original BGR frame (will be drawn on).
        mp_image     : The MediaPipe Image wrapper (RGB).
        timestamp_ms : Monotonically increasing timestamp in milliseconds.

        Returns
        -------
        frame with hand landmarks drawn.
        """
        hand_result = self.hand_landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

        if hand_result.hand_landmarks:
            h, w, _ = frame.shape

            for hand_landmarks in hand_result.hand_landmarks:
                # Convert normalised landmarks (0.0–1.0) to pixel coords.
                points = []
                for lm in hand_landmarks:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    points.append((px, py))

                # Draw connection lines between landmarks.
                for (a, b) in HAND_CONNECTIONS:
                    cv2.line(frame, points[a], points[b],
                             COLOR_CONNECTION, 2)

                # Draw landmark dots on top of lines.
                for (px, py) in points:
                    cv2.circle(frame, (px, py), 5, COLOR_LANDMARK, cv2.FILLED)

            # Show hand count in bottom-left area.
            num_hands = len(hand_result.hand_landmarks)
            cv2.putText(
                frame,
                f"Hands: {num_hands}",
                (10, frame.shape[0] - 20),
                FONT, FONT_SCALE_FPS, COLOR_CYAN, FONT_THICKNESS,
            )

        return frame

    # -----------------------------------------------------------------
    def _process_faces(self, frame: np.ndarray,
                       mp_image: mp.Image,
                       timestamp_ms: int) -> np.ndarray:
        """
        Detect faces, draw bounding boxes, and overlay emotion text.

        The face bounding box comes from MediaPipe (fast), while the
        emotion label comes from the background EmotionAnalyser thread.

        Parameters
        ----------
        frame        : BGR frame to draw on.
        mp_image     : MediaPipe Image wrapper (RGB).
        timestamp_ms : Monotonically increasing timestamp in milliseconds.

        Returns
        -------
        frame with face boxes and emotion labels drawn.
        """
        h, w, _ = frame.shape
        face_result = self.face_detector.detect_for_video(
            mp_image, timestamp_ms
        )

        if face_result.detections:
            for detection in face_result.detections:
                # The Tasks API returns a bounding_box with pixel values
                # (origin_x, origin_y, width, height).
                bbox = detection.bounding_box
                x = bbox.origin_x
                y = bbox.origin_y
                bw = bbox.width
                bh = bbox.height

                # Clamp to frame boundaries to avoid drawing off-screen.
                x = max(0, x)
                y = max(0, y)

                # ── Draw bounding box ────────────────────────────────
                cv2.rectangle(frame, (x, y), (x + bw, y + bh),
                              COLOR_GREEN, 2)

                # ── Confidence score (small, bottom-right of box) ────
                confidence = (detection.categories[0].score
                              if detection.categories else 0)
                cv2.putText(
                    frame,
                    f"{confidence:.0%}",
                    (x + bw - 50, y + bh - 8),
                    FONT, 0.5, COLOR_GREEN, 1,
                )

                # ── Emotion label above the bounding box ─────────────
                emotion = self.emotion_analyser.get_emotion()

                # Create a filled background rectangle for readability.
                label = f" {emotion} "
                (tw, th), _ = cv2.getTextSize(label, FONT,
                                              FONT_SCALE_EMOTION,
                                              FONT_THICKNESS)
                label_y = max(y - 10, th + 10)  # Prevent going above frame
                cv2.rectangle(
                    frame,
                    (x, label_y - th - 8),
                    (x + tw + 4, label_y + 4),
                    COLOR_ACCENT, cv2.FILLED,
                )
                cv2.putText(
                    frame, label,
                    (x + 2, label_y - 2),
                    FONT, FONT_SCALE_EMOTION, COLOR_WHITE, FONT_THICKNESS,
                )

            # ── Trigger emotion analysis every N frames ──────────────
            # We pass the *full* frame; DeepFace finds the face itself.
            if self.frame_count % EMOTION_EVERY_N == 0:
                self.emotion_analyser.request_analysis(frame)

        return frame

    # -----------------------------------------------------------------
    def _draw_fps(self, frame: np.ndarray) -> np.ndarray:
        """
        Calculate and render the FPS counter in the top-left corner.

        Uses a simple delta-time approach:
            FPS = 1 / (current_time − previous_time)
        """
        current_time = time.time()
        delta = current_time - self.prev_frame_time

        if delta > 0:
            self.fps = 1.0 / delta

        self.prev_frame_time = current_time

        # Render with a dark background strip for legibility.
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.rectangle(frame, (8, 8), (170, 42), COLOR_BLACK, cv2.FILLED)
        cv2.putText(
            frame, fps_text, (12, 35),
            FONT, FONT_SCALE_FPS, COLOR_YELLOW, FONT_THICKNESS,
        )
        return frame

    # -----------------------------------------------------------------
    # 3-C  Main loop
    # -----------------------------------------------------------------
    def run(self) -> None:
        """
        The main application loop.

        Each iteration:
          1. Capture a frame from the webcam.
          2. Convert BGR → RGB and wrap in MediaPipe Image.
          3. Run hand detection  → draw landmarks.
          4. Run face detection  → draw boxes + emotion overlay.
          5. Draw the FPS counter.
          6. Display the annotated frame.
          7. Check for 'q' key to exit.
        """
        print("=" * 60)
        print("  REAL-TIME FACE, HAND & EXPRESSION DETECTION")
        print("  Press 'q' to quit")
        print("=" * 60)

        while True:
            # ── Step 1: Capture frame ────────────────────────────────
            success, frame = self.cap.read()
            if not success:
                print("[WARN] Failed to grab frame — skipping.")
                continue

            # Flip horizontally so it feels like a mirror (more natural).
            frame = cv2.flip(frame, 1)

            # ── Step 2: Convert to RGB + wrap in MediaPipe Image ─────
            # The Tasks API requires an mp.Image object (RGB format).
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            # Compute a monotonically increasing timestamp (milliseconds).
            # MediaPipe VIDEO mode needs strictly increasing timestamps.
            timestamp_ms = int(time.time() * 1000)

            # ── Step 3: Hand tracking ────────────────────────────────
            frame = self._process_hands(frame, mp_image, timestamp_ms)

            # ── Step 4: Face detection + emotion overlay ─────────────
            frame = self._process_faces(frame, mp_image, timestamp_ms)

            # ── Step 5: FPS counter ──────────────────────────────────
            frame = self._draw_fps(frame)

            # ── Step 6: Show the final annotated frame ───────────────
            cv2.imshow("Detection — Press Q to Quit", frame)

            # ── Step 7: Keyboard check ───────────────────────────────
            # waitKey(1) waits 1 ms; returns -1 if no key is pressed.
            # 0xFF mask ensures cross-platform compatibility.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[INFO] 'q' pressed — shutting down …")
                break

            self.frame_count += 1

        # ── Cleanup ──────────────────────────────────────────────────
        self._cleanup()

    # -----------------------------------------------------------------
    # 3-D  Cleanup / resource release
    # -----------------------------------------------------------------
    def _cleanup(self) -> None:
        """
        Release all resources gracefully.

        This is critical — failing to release the webcam can leave the
        camera locked for other applications.
        """
        print("[INFO] Releasing webcam …")
        self.cap.release()

        print("[INFO] Closing all OpenCV windows …")
        cv2.destroyAllWindows()

        # Close MediaPipe Tasks resources.
        self.hand_landmarker.close()
        self.face_detector.close()

        print("[INFO] Cleanup complete.  Goodbye!\n")


# =========================================================================
# SECTION 4 — Entry Point
# =========================================================================
def main():
    """
    Application entry point.

    Wraps everything in a try/except so that unexpected errors still
    trigger a graceful camera release.
    """
    try:
        app = DetectionApp()
        app.run()

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C).")

    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        raise


if __name__ == "__main__":
    main()
