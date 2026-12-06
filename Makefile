.PHONY: setup test run all clean

setup:
	pip install -r requirements.txt

test:
	pytest -v

run:
	python -m src.pipeline

all: test run

clean:
	rm -rf artifacts/*