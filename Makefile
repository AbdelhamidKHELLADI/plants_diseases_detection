train_mobile_net:
	python -m src.train_MobileNet --batch_size 32 --learning_rate 0.001 --num_epochs 10
train_efficient_net:
	python -m src.train_EfficientNet

eval_mobile_net:
	python -m src.evaluate_mn
convert:
	python -m src.convert_to_onnx