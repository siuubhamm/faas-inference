import lithops
import json
import time

def iris_light(features):
    return {"features": features}

def iris_heavy(features):
    return {"features": features}

def get_iluvatar_config(func_name, memory):
    return {
        'lithops': {
            'backend': 'iluvatar',
            'storage': 'redis',
            'log_level': 'INFO'
        },
        'iluvatar': {
            'host': '127.0.0.1',
            'port': '8079',
            'docker_user': 'sk213',
            'worker_url': 'http://127.0.0.1:8079',
            'runtime': f'docker.io/sk213/{func_name}:v2',
            'runtime_memory': memory,
            'function_name': func_name,
            'function_version': '1',
            'max_workers': 5
        },
        'redis': {
            'host': '127.0.0.1',
            'port': 6379
        }
    }

def run_iris_cascade(features, threshold=0.85):
    print(f"Invoking iris_light:")
    light_config = get_iluvatar_config('iris_light', memory=128)
    fexec_light = lithops.FunctionExecutor(config=light_config)

    start_time = time.time()
    future_light = fexec_light.call_async(iris_light, {"features": features})
    
    res_light = fexec_light.get_result([future_light])
    end_time = time.time()
    
    confidence = res_light.get('confidence', 0.0)
    prediction = res_light.get('prediction')
    duration = res_light.get('duration_sec', 0.0)
    is_cold = res_light.get('was_cold', False)

    print(f"Light Model Stats:")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Container Latency: {duration:.6f}s")
    print(f"E2E Latency:       {end_time - start_time:.6f}s")
    print(f"Cold Start:        {is_cold}")

    if confidence < threshold:
        print(f"\nConfidence {confidence:.4f} < {threshold}. Escalating to Heavy Model:")
        heavy_config = get_iluvatar_config('iris_heavy', memory=512)
        fexec_heavy = lithops.FunctionExecutor(config=heavy_config)
        
        start_heavy = time.time()
        future_heavy = fexec_heavy.call_async(iris_heavy, {"features": features})
        res_heavy = fexec_heavy.get_result([future_heavy])
        end_heavy = time.time()

        h_dur = res_heavy.get('duration_sec', 0.0)
        h_cold = res_heavy.get('was_cold', False)
        
        print(f"Heavy Model Stats:")
        print(f"Container Latency: {h_dur:.6f}s")
        print(f"E2E Latency:       {end_heavy - start_heavy:.6f}s")
        print(f"Cold Start:        {h_cold}")
        
        return res_heavy 
    
    return res_light

if __name__ == '__main__':
    test_input = [5.1, 1.8, 1.7, 1.5]
    
    final_output = run_iris_cascade(test_input, threshold=0.7)
    
    print(f"\nFinal Output")
    print(json.dumps(final_output, indent=2))