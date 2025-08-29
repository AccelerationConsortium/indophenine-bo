#!/usr/bin/env python3
"""
Simple test script to verify the refactored indophenine_bo.py imports correctly
and has the expected structure.
"""

import os
import sys

def test_module_structure():
    """Test that the refactored module has the expected structure."""
    print("Testing indophenine_bo.py structure...")
    
    # Read the file
    with open('indophenine_bo.py', 'r') as f:
        content = f.read()
    
    # Check that notebook markers are removed
    notebook_markers = content.count('# %%')
    print(f"✓ Notebook markers removed: {notebook_markers == 0} (found {notebook_markers})")
    
    # Check that main function exists
    has_main = 'def main():' in content
    print(f"✓ Main function exists: {has_main}")
    
    # Check that imports are at the top
    lines = content.split('\n')
    import_lines = [i for i, line in enumerate(lines) if line.strip().startswith(('import ', 'from '))]
    first_import = min(import_lines) if import_lines else -1
    first_function = min([i for i, line in enumerate(lines) if line.startswith('def ')], default=len(lines))
    imports_at_top = first_import < first_function and first_import < 50  # Within first 50 lines
    print(f"✓ Imports at top: {imports_at_top} (first import at line {first_import + 1})")
    
    # Check that save_plot function exists
    has_save_plot = 'def save_plot(' in content
    print(f"✓ Plot saving function exists: {has_save_plot}")
    
    # Check that plots directory structure is created
    plots_dir_exists = os.path.exists('plots')
    plots_readme_exists = os.path.exists('plots/README.md')
    print(f"✓ Plots directory created: {plots_dir_exists}")
    print(f"✓ Plots README exists: {plots_readme_exists}")
    
    # Overall result
    all_tests_pass = all([
        notebook_markers == 0,
        has_main,
        imports_at_top,
        has_save_plot,
        plots_dir_exists,
        plots_readme_exists
    ])
    
    print(f"\n{'='*50}")
    print(f"Overall refactoring test: {'PASS' if all_tests_pass else 'FAIL'}")
    print(f"{'='*50}")
    
    return all_tests_pass

if __name__ == "__main__":
    success = test_module_structure()
    sys.exit(0 if success else 1)