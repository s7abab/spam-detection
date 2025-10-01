# Spam Detection Prediction Script
import joblib
import numpy as np

def load_model():
    """Load the trained model and vectorizer"""
    try:
        model = joblib.load('spam_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        print("Model and vectorizer loaded successfully!")
        return model, vectorizer
    except FileNotFoundError as e:
        print(f"Error loading model: {e}")
        print("Please run train.py first to train and save the model.")
        return None, None

def predict_message(message, model, vectorizer):
    """Predict if a single message is spam or ham"""
    # Transform the message using the saved vectorizer
    message_tfidf = vectorizer.transform([message])
    
    # Make prediction
    prediction = model.predict(message_tfidf)[0]
    probability = model.predict_proba(message_tfidf)[0]
    
    # Get confidence scores
    ham_prob = probability[0]
    spam_prob = probability[1]
    
    return prediction, ham_prob, spam_prob

def predict_multiple_messages(messages, model, vectorizer):
    """Predict multiple messages at once"""
    # Transform all messages
    messages_tfidf = vectorizer.transform(messages)
    
    # Make predictions
    predictions = model.predict(messages_tfidf)
    probabilities = model.predict_proba(messages_tfidf)
    
    results = []
    for i, (msg, pred, prob) in enumerate(zip(messages, predictions, probabilities)):
        ham_prob = prob[0]
        spam_prob = prob[1]
        results.append({
            'message': msg,
            'prediction': 'Spam' if pred == 1 else 'Ham',
            'spam_probability': spam_prob,
            'ham_probability': ham_prob
        })
    
    return results

def main():
    # Load the trained model and vectorizer
    model, vectorizer = load_model()
    
    if model is None or vectorizer is None:
        return
    
    print("\n" + "="*50)
    print("SPAM DETECTION PREDICTION SYSTEM")
    print("="*50)
    
    while True:
        print("\nChoose an option:")
        print("1. Predict a single message")
        print("2. Predict multiple messages")
        print("3. Test with sample messages")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            message = input("\nEnter the message to classify: ").strip()
            if message:
                pred, ham_prob, spam_prob = predict_message(message, model, vectorizer)
                print(f"\nMessage: {message}")
                print(f"Prediction: {'Spam' if pred == 1 else 'Ham'}")
                print(f"Confidence: {spam_prob:.2%} spam, {ham_prob:.2%} ham")
            else:
                print("Please enter a valid message.")
        
        elif choice == '2':
            print("\nEnter messages (press Enter twice when done):")
            messages = []
            while True:
                msg = input()
                if msg == "":
                    break
                messages.append(msg)
            
            if messages:
                results = predict_multiple_messages(messages, model, vectorizer)
                print(f"\nPredictions for {len(messages)} messages:")
                print("-" * 60)
                for result in results:
                    print(f"Message: {result['message']}")
                    print(f"Prediction: {result['prediction']}")
                    print(f"Confidence: {result['spam_probability']:.2%} spam, {result['ham_probability']:.2%} ham")
                    print("-" * 60)
            else:
                print("No messages entered.")
        
        elif choice == '3':
            # Test with sample messages
            sample_messages = [
                "Congratulations! You've won a $1000 gift card! Click here to claim now!",
                "Hey, are we meeting today at 3 PM?",
                "URGENT: Your account will be closed. Verify now at www.bank-verify.com",
                "Thanks for the meeting yesterday. Let's discuss the project tomorrow.",
                "WINNER! You've been selected for our $5000 prize. Call now to claim!",
                "Can you pick up some milk on your way home?",
                "Free money! No catch! Click here: www.freemoney.com",
                "Meeting moved to 2 PM tomorrow. See you there!"
            ]
            
            print(f"\nTesting with {len(sample_messages)} sample messages:")
            print("-" * 80)
            results = predict_multiple_messages(sample_messages, model, vectorizer)
            
            for result in results:
                print(f"Message: {result['message']}")
                print(f"Prediction: {result['prediction']} (Confidence: {result['spam_probability']:.2%} spam)")
                print("-" * 80)
        
        elif choice == '4':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
