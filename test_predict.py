# Simple test script for spam detection prediction
import joblib

def test_predictions():
    """Test the saved model with sample messages"""
    try:
        # Load the trained model and vectorizer
        model = joblib.load('spam_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        print("Model and vectorizer loaded successfully!")
        
        # Test messages
        test_messages = [
            "Congratulations! You've won a $1000 gift card! Click here to claim now!",
            "Hey, are we meeting today at 3 PM?",
            "URGENT: Your account will be closed. Verify now at www.bank-verify.com",
            "Thanks for the meeting yesterday. Let's discuss the project tomorrow.",
            "WINNER! You've been selected for our $5000 prize. Call now to claim!",
            "Can you pick up some milk on your way home?",
            "Free money! No catch! Click here: www.freemoney.com",
            "Meeting moved to 2 PM tomorrow. See you there!"
        ]
        
        print("\n" + "="*80)
        print("SPAM DETECTION TEST RESULTS")
        print("="*80)
        
        # Transform messages and make predictions
        messages_tfidf = vectorizer.transform(test_messages)
        predictions = model.predict(messages_tfidf)
        probabilities = model.predict_proba(messages_tfidf)
        
        for i, (msg, pred, prob) in enumerate(zip(test_messages, predictions, probabilities)):
            ham_prob = prob[0]
            spam_prob = prob[1]
            prediction_text = 'Spam' if pred == 1 else 'Ham'
            
            print(f"\nMessage {i+1}: {msg}")
            print(f"Prediction: {prediction_text}")
            print(f"Confidence: {spam_prob:.2%} spam, {ham_prob:.2%} ham")
            print("-" * 80)
            
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run train.py first to train and save the model.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    test_predictions()
