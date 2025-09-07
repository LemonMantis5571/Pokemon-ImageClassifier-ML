import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import joblib
import numpy as np
import matplotlib.pyplot as plt

class PokemonTypeClassifier:
    def __init__(self, model_path, label_encoder_path):
        """
        Initialize the Pokemon Type Classifier
        
        Args:
            model_path: Path to the saved model (.pth file)
            label_encoder_path: Path to the saved label encoder (.pkl file)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load the label encoder
        self.label_encoder = joblib.load(label_encoder_path)
        self.num_classes = len(self.label_encoder.classes_)
        print(f"Loaded label encoder with {self.num_classes} classes")
        print(f"Classes: {list(self.label_encoder.classes_)}")
        
        # Create and load the model
        self.model = self._create_model()
        self._load_model_weights(model_path)
        
        # Define image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _create_model(self):
        """Create the model architecture (must match training exactly)"""
        # Use ResNet50 architecture to match your training script
        model = models.resnet50(pretrained=False)
        
        # Replace the final classifier layer to match your training architecture
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, self.num_classes)
        )
        
        model.to(self.device)
        return model
    
    def _load_model_weights(self, model_path):
        """Load the trained model weights with proper error handling"""
        try:
            # Try loading with weights_only=False for PyTorch 2.6+ compatibility
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except Exception as e:
            print(f"Loading with weights_only=False failed: {e}")
            try:
                # Fallback to older PyTorch loading method
                checkpoint = torch.load(model_path, map_location=self.device)
            except Exception as e2:
                print(f"Error loading checkpoint: {e2}")
                raise e2
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            val_acc = checkpoint.get('val_accuracy', None)
            if val_acc is not None:
                print(f"Model loaded! Best validation accuracy from training: {val_acc:.2f}%")
            else:
                print("Model loaded successfully!")
        else:
            # Direct state dict
            self.model.load_state_dict(checkpoint)
            print("Model loaded successfully!")
        
        self.model.eval()  # Set to evaluation mode
    
    def predict_single_image(self, image_path_or_pil):
        """
        Predict the Pokemon type for a single image
        
        Args:
            image_path_or_pil: Either path to image file or PIL Image object
            
        Returns:
            dict: Contains prediction, confidence, and all probabilities
        """
        # Load and preprocess the image
        if isinstance(image_path_or_pil, str):
            image = Image.open(image_path_or_pil).convert('RGB')
        else:
            image = image_path_or_pil.convert('RGB')
        
        # Apply transforms and add batch dimension
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
            
            # Convert to CPU and extract values
            probabilities = probabilities.cpu().numpy()[0]
            predicted_class = predicted_class.cpu().item()
            confidence = confidence.cpu().item()
        
        # Convert prediction to class name
        predicted_type = self.label_encoder.inverse_transform([predicted_class])[0]
        
        # Prepare results dictionary
        results = {
            'predicted_type': predicted_type,
            'confidence': confidence,
            'predicted_class_index': predicted_class,
            'all_probabilities': {
                class_name: float(prob) 
                for class_name, prob in zip(self.label_encoder.classes_, probabilities)
            }
        }
        
        return results
    
    def predict_batch(self, image_paths):
        """
        Predict Pokemon types for multiple images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            list: List of prediction dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_single_image(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def get_top_predictions(self, image_path_or_pil, top_k=5):
        """
        Get top K predictions for an image
        
        Args:
            image_path_or_pil: Either path to image file or PIL Image object
            top_k: Number of top predictions to return
            
        Returns:
            list: List of (type, confidence) tuples
        """
        result = self.predict_single_image(image_path_or_pil)
        
        # Sort predictions by confidence
        sorted_probs = sorted(
            result['all_probabilities'].items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return sorted_probs[:top_k]
    
    def visualize_prediction(self, image_path_or_pil, top_k=5, figsize=(12, 6)):
        """
        Visualize prediction results with image and confidence bars
        
        Args:
            image_path_or_pil: Either path to image file or PIL Image object
            top_k: Number of top predictions to show
            figsize: Figure size for matplotlib
        """
        # Load the original image for display
        if isinstance(image_path_or_pil, str):
            image = Image.open(image_path_or_pil).convert('RGB')
            title_suffix = f"Image: {image_path_or_pil.split('/')[-1]}"
        else:
            image = image_path_or_pil.convert('RGB')
            title_suffix = "Uploaded Image"
        
        # Get predictions
        top_predictions = self.get_top_predictions(image_path_or_pil, top_k)
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Display the image
        ax1.imshow(image)
        ax1.axis('off')
        ax1.set_title(f'Pokemon Image\n{title_suffix}')
        
        # Display prediction bars
        types, confidences = zip(*top_predictions)
        y_pos = np.arange(len(types))
        
        bars = ax2.barh(y_pos, confidences, alpha=0.8)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(types)
        ax2.set_xlabel('Confidence')
        ax2.set_title(f'Top {top_k} Predictions')
        ax2.set_xlim(0, 1)
        
        # Add confidence values to bars
        for i, (bar, conf) in enumerate(zip(bars, confidences)):
            ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{conf:.3f}', va='center')
        
        plt.tight_layout()
        plt.show()
        
        # Print prediction results
        print(f"\nPrediction Results:")
        print(f"Most likely type: {types[0]} (confidence: {confidences[0]:.3f})")
        print(f"\nTop {top_k} predictions:")
        for i, (ptype, conf) in enumerate(top_predictions, 1):
            print(f"{i}. {ptype}: {conf:.3f}")


def main():
    """Main function to demonstrate the classifier usage"""
    
    # Initialize the classifier with your trained model
    classifier = PokemonTypeClassifier(
        model_path="./models/best_pokemon_grouped_classifier.pth",  # Updated to use your best model
        label_encoder_path="./models/label_encoder.pkl"
    )
    
    # Example 1: Single image prediction
    print("=== Single Image Prediction ===")
    try:
        # Update this path to your test image
        image_path = "./images/nidorina.jpg"
        result = classifier.predict_single_image(image_path)
        
        print(f"Predicted type: {result['predicted_type']}")
        print(f"Confidence: {result['confidence']:.3f}")
        
        # Show top 3 predictions
        top_3 = classifier.get_top_predictions(image_path, top_k=3)
        print("\nTop 3 predictions:")
        for i, (ptype, conf) in enumerate(top_3, 1):
            print(f"{i}. {ptype}: {conf:.3f}")
            
        # Visualize the prediction
        print("\nVisualizing prediction...")
        classifier.visualize_prediction(image_path_or_pil=image_path)
            
    except FileNotFoundError:
        print("Image file not found. Please provide a valid image path.")
        print("You can test with any Pokemon image by updating the 'image_path' variable.")
    
    # Example 2: Batch prediction
    print("\n=== Batch Prediction ===")
    image_paths = [
        "./images/pikachu.jpg",
        "./images/raticate.jpg", 
        "./images/ninetails.jpg"
    ]
    
    batch_results = classifier.predict_batch(image_paths)
    for result in batch_results:
        if 'error' not in result:
            print(f"{result['image_path']}: {result['predicted_type']} "
                  f"(confidence: {result['confidence']:.3f})")
        else:
            print(f"{result['image_path']}: Error - {result['error']}")


def predict_from_url(classifier, image_url):
    """Example: Predict from an image URL"""
    import requests
    from io import BytesIO
    
    try:
        response = requests.get(image_url)
        image = Image.open(BytesIO(response.content))
        
        result = classifier.predict_single_image(image)
        print(f"URL: {image_url}")
        print(f"Predicted type: {result['predicted_type']}")
        print(f"Confidence: {result['confidence']:.3f}")
        
        return result
    except Exception as e:
        print(f"Error processing URL {image_url}: {str(e)}")
        return None


if __name__ == "__main__":
    main()