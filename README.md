1. set up venv using `python3 -m venv .venv` and activate it `source .venv/bin/activate`
2. install the deps: `pip install -r requirements.txt`
3. lock the deps: `pip freeze > requirements.txt`
4. format the code `black .`
5. copy environment `cp env.example .env`
6. run `python main.py`