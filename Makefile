PYTHON ?= $(HOME)/Scratch/roymurali/madhavam/bin/python

.PHONY: preprocess train predict all

preprocess:
	$(PYTHON) -m scripts.preprocess

train:
	$(PYTHON) -m scripts.train

predict:
	$(PYTHON) -m scripts.predict

all: preprocess train predict
