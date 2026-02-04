# 1. Install prerequisites
## Install Python

* Download: https://www.python.org/downloads/
* During install, check ✅ “Add Python to PATH”

Verify:

```bash
python --version
```

## Install VS Code

* Download: https://code.visualstudio.com/

## Install VS Code Python Extension
* Open VS Code
* Go to Extensions (Ctrl+Shift+X)
* Install: Python (by Microsoft)

# 2. Create a new project folder
## Option A — Using VS Code
1. Open VS Code
2. Click File → Open Folder
3. Create a folder:
    ```nginx
    my_python_project
    ```
4. Click Select Folder

# 3. Create a virtual environment (BEST PRACTICE)
Open VS Code terminal:
```nginx
Ctrl + `
```
Run:
```nginx
python -m venv .venv
```
### Activate it
#### Windows
```bash
.venv\Scripts\activate
```
#### Mac / Linux
```bash
source .venv/bin/activate
```
You should see:
```scss
(.venv)
```

# 4. Tell VS Code to use your venv

Press:
```css
Ctrl + Shift + P
```

Search:
```vbnet
Python: Select Interpreter
```

Choose:
```
.venv
```
# 5. Create project structure

In Explorer panel, create:
```css
my_python_project/
  .venv/
  src/
    main.py
  tests/
  .gitignore
  requirements.txt
  README.md
```
# 6. Add starter files
### main.py
```python
def main():
    print("Hello, VS Code Python Project!")

if __name__ == "__main__":
    main()
```
### .gitignore
```bash
.venv/
__pycache__/
*.pyc
.env
```
### requirements.txt
```bash
# Add dependencies here
```

### README.md
```md
# My Python Project

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
### Run
```bash
python src/main.py
```
```yaml
---
# 7. Run your project

In terminal:

python src/main.py
```

Output:
```css
Hello, VS Code Python Project!
```

# 8. Enable debugging (1-click Run)

Click:
```mathematica
Run → Add Configuration → Python File
```
Now you can press:
```nginx
F5
```
To debug your program

# 9. Install packages properly
Example:
```bash
pip install requests
pip freeze > requirements.txt
```

# 10. Recommended VS Code Settings (Pro Level)
Create folder:
```bash
.vscode/settings.json
```
Add:
```json
{
  "python.defaultInterpreterPath": ".venv/bin/python",
  "python.formatting.provider": "black",
  "editor.formatOnSave": true
}
```

Install formatter:
```bash
pip install black
```

# Professional Project Layout (Optional but powerful)
```css
my_python_project/
  src/
    myapp/
      __init__.py
      app.py
      services.py
  tests/
  pyproject.toml

```
Run like:
```bash
python -m myapp.app
```