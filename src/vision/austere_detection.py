import cv2
import numpy as np
import pandas as pd
import pickle
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

try:
    from deepface import DeepFace
except Exception:
    DeepFace = None

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')


class AutismDetectionSystem:
    def __init__(self):
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        self.scaler = StandardScaler()
        self.autism_model = None

    def extract_faces_from_video(self, video_path, max_frames=30):
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0

        if not cap.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total_frames // max_frames)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % interval == 0:
                frames.append(frame)

            frame_count += 1
            if len(frames) >= max_frames:
                break

        cap.release()
        return frames

    def analyze_emotion_in_frame(self, frame):
        try:
            result = DeepFace.analyze(
                img_path=frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )

            if isinstance(result, list):
                emotions = result[0]['emotion']
            else:
                emotions = result['emotion']

            return emotions

        except Exception as e:
            print(f"情感分析失败: {e}")
            return {emotion: 1.0 / len(self.emotion_labels) for emotion in self.emotion_labels}

    def process_single_video(self, video_path):
        print(f"正在处理视频: {video_path}")

        if not os.path.exists(video_path):
            print(f"错误: 视频文件不存在: {video_path}")
            return np.zeros(len(self.emotion_labels), dtype=np.float32)

        frames = self.extract_faces_from_video(video_path)
        if not frames:
            print(f"警告: 无法从视频 {video_path} 中提取帧")
            return np.zeros(len(self.emotion_labels), dtype=np.float32)

        all_emotions = []
        for i, frame in enumerate(frames):
            emotions = self.analyze_emotion_in_frame(frame)
            all_emotions.append(emotions)

        if not all_emotions:
            return np.ones(len(self.emotion_labels), dtype=np.float32) / len(self.emotion_labels)

        emotion_features = np.zeros(len(self.emotion_labels), dtype=np.float32)
        for emotions in all_emotions:
            for i, emotion in enumerate(self.emotion_labels):
                emotion_features[i] += float(emotions.get(emotion, 0.0))

        emotion_features = emotion_features / len(all_emotions)
        print(f"视频情感分析完成: {dict(zip(self.emotion_labels, emotion_features))}")
        return emotion_features

    def create_emotion_matrix(self, video_paths):
        if len(video_paths) != 3:
            raise ValueError("需要提供恰好3个视频文件")

        emotion_matrix = []
        for i, video_path in enumerate(video_paths):
            print(f"\n=== 处理第 {i + 1} 个视频 ===")
            emotions = self.process_single_video(video_path)
            emotion_matrix.append(emotions)

        return np.array(emotion_matrix, dtype=np.float32)

    def train_autism_model(self, training_data_path):
        print("开始训练自闭症检测模型...")

        data = pd.read_csv(training_data_path)
        feature_columns = [f'video{i + 1}_{emotion}' for i in range(3) for emotion in self.emotion_labels]

        X = data[feature_columns].values
        y = data['label'].values

        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        self.autism_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.autism_model.fit(X_train, y_train)

        y_pred = self.autism_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"模型准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred))

        self.save_models()

    def predict_autism(self, video_paths):
        if self.autism_model is None:
            raise ValueError("模型尚未训练或加载")

        emotion_matrix = self.create_emotion_matrix(video_paths)
        features = emotion_matrix.flatten().reshape(1, -1)
        features_scaled = self.scaler.transform(features)

        prediction = self.autism_model.predict(features_scaled)[0]
        probability = self.autism_model.predict_proba(features_scaled)[0]

        return {
            'prediction': int(prediction),
            'probability': {
                'normal': float(probability[0]),
                'autism': float(probability[1])
            },
            'emotion_matrix': emotion_matrix.tolist()
        }

    def save_models(self):
        os.makedirs('intermediate_results', exist_ok=True)
        with open(os.path.join('intermediate_results','autism_model.pkl'), 'wb') as f:
            pickle.dump(self.autism_model, f)
        with open(os.path.join('intermediate_results','scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        print("模型已保存")

    def load_models(self):
        try:
            with open(os.path.join('intermediate_results','autism_model.pkl'), 'rb') as f:
                self.autism_model = pickle.load(f)
            with open(os.path.join('intermediate_results','scaler.pkl'), 'rb') as f:
                self.scaler = pickle.load(f)
            print("模型加载成功")
            return True
        except FileNotFoundError:
            print("未找到预训练模型文件")
            return False