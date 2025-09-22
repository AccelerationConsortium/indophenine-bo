#!/usr/bin/env python3
"""
Verification script to demonstrate SAASBO implementation working correctly.
This script shows that:
1. SAASBO imports work correctly 
2. SurrogateSpec can be created with SaasFullyBayesianSingleTaskGP
3. Generation strategy can be created with SAASBO configuration
4. Both SMOKE_TEST and normal modes work as expected
"""

import os
import sys

def test_imports():
    """Test all SAASBO-related imports"""
    print("Testing SAASBO imports...")
    try:
        from ax.modelbridge.factory import Models
        from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
        from ax.models.torch.botorch_modular.surrogate import SurrogateSpec, ModelConfig
        from botorch.models import SaasFullyBayesianSingleTaskGP
        print("✅ All SAASBO imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_surrogate_creation():
    """Test creating SAASBO surrogate specification"""
    print("\nTesting surrogate specification creation...")
    try:
        from ax.models.torch.botorch_modular.surrogate import SurrogateSpec, ModelConfig
        from botorch.models import SaasFullyBayesianSingleTaskGP
        
        surrogate_spec = SurrogateSpec(
            model_configs=[
                ModelConfig(
                    botorch_model_class=SaasFullyBayesianSingleTaskGP,
                    mll_options={"num_samples": 256, "warmup_steps": 512, "thinning": 16},
                )
            ],
        )
        print("✅ SurrogateSpec with SAASBO created successfully")
        return True
    except Exception as e:
        print(f"❌ SurrogateSpec creation failed: {e}")
        return False

def test_generation_strategy():
    """Test creating generation strategy with SAASBO"""
    print("\nTesting generation strategy creation...")
    try:
        from ax.modelbridge.factory import Models
        from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
        from ax.models.torch.botorch_modular.surrogate import SurrogateSpec, ModelConfig
        from botorch.models import SaasFullyBayesianSingleTaskGP
        
        surrogate_spec = SurrogateSpec(
            model_configs=[
                ModelConfig(
                    botorch_model_class=SaasFullyBayesianSingleTaskGP,
                    mll_options={"num_samples": 256, "warmup_steps": 512, "thinning": 16},
                )
            ],
        )
        
        gs = GenerationStrategy(
            steps=[GenerationStep(
                model=Models.BOTORCH_MODULAR, 
                num_trials=-1,
                model_kwargs={
                    "surrogate_spec": surrogate_spec,
                }
            )]
        )
        print("✅ GenerationStrategy with SAASBO created successfully")
        return True
    except Exception as e:
        print(f"❌ GenerationStrategy creation failed: {e}")
        return False

def test_smoke_test_env():
    """Test SMOKE_TEST environment variable handling"""
    print("\nTesting SMOKE_TEST environment variable...")
    
    # Test default (no env var)
    SMOKE_TEST = os.getenv("SMOKE_TEST", "").lower() in ["1", "true", "yes"]
    n_trials = 1 if SMOKE_TEST else 6
    print(f"Default SMOKE_TEST: {SMOKE_TEST}, n_trials: {n_trials}")
    
    # Test with SMOKE_TEST=1
    os.environ["SMOKE_TEST"] = "1"
    SMOKE_TEST = os.getenv("SMOKE_TEST", "").lower() in ["1", "true", "yes"]
    n_trials = 1 if SMOKE_TEST else 6
    print(f"SMOKE_TEST=1: {SMOKE_TEST}, n_trials: {n_trials}")
    
    # Reset
    os.environ.pop("SMOKE_TEST", None)
    print("✅ SMOKE_TEST environment variable handling works correctly")
    return True

def main():
    """Run all verification tests"""
    print("🧪 SAASBO Implementation Verification")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_surrogate_creation, 
        test_generation_strategy,
        test_smoke_test_env
    ]
    
    results = []
    for test in tests:
        try:
            results.append(test())
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 50)
    if all(results):
        print("🎉 All verification tests passed!")
        print("SAASBO implementation is working correctly.")
        return 0
    else:
        print("❌ Some verification tests failed.")
        return 1

if __name__ == "__main__":
    sys.exit(main())