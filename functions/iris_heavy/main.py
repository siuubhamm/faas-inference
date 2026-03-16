import pickle
import base64
import redis
import numpy as np

def main(args):
    features = None
    
    # 1. Open the Lithops envelope
    try:
        # Decode the initial wrapper
        payload = pickle.loads(base64.b64decode(args['data']))
        
        # 2. Extract from 'data_byte_strs' (the actual user data list)
        if 'data_byte_strs' in payload and payload['data_byte_strs']:
            # The user arguments are usually the first item in this list, 
            # and they are also pickled!
            user_data = pickle.loads(payload['data_byte_strs'][0])
            
            if isinstance(user_data, dict):
                features = user_data.get('features')
            elif isinstance(user_data, list):
                # Fallback if features was passed as a positional arg
                features = user_data
    except Exception as e:
        return {"body": {"error": f"Extraction crash: {str(e)}"}}

    # Fallback for manual curls (direct JSON)
    if features is None:
        features = args.get('features')

    # Final validation before inference
    if features is None:
        return {
            "body": {
                "error": "Features not found in data_byte_strs",
                "payload_keys": list(payload.keys()) if 'payload' in locals() else "None"
            }
        }

    # --- INFERENCE ---
    try:
        r = redis.Redis(host='172.17.0.1', port=6379, socket_timeout=5)
        # Use 'iris_light' or 'iris_heavy' depending on the image
        model_blob = r.get('iris_heavy') 
        model = pickle.loads(model_blob)
        
        input_data = np.array(features).reshape(1, -1)
        probs = model.predict_proba(input_data)[0]
        
        return {
            "body": {
                "model": "heavy", 
                "prediction": int(model.predict(input_data)[0]),
                "confidence": float(np.max(probs))
            }
        }
    except Exception as e:
        return {"body": {"error": f"Inference crash: {str(e)}"}}