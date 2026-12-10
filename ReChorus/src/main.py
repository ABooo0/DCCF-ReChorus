# -*- coding: UTF-8 -*-

import os
import sys
import pickle
import logging
import argparse
from copy import copy
import tempfile
import numpy as np
import pandas as pd
import torch

from helpers import *
from models.general import *
from models.sequential import *
from models.developing import *
from models.context import *
from models.context_seq import *
from models.reranker import *
from utils import utils


def parse_global_args(parser):
	parser.add_argument('--gpu', type=str, default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
						help='Override CUDA_VISIBLE_DEVICES, or pass an empty string for CPU only.')
	parser.add_argument('--verbose', type=int, default=logging.INFO,
						help='Logging Level, 0, 10, ..., 50')
	parser.add_argument('--log_file', type=str, default='',
						help='Logging file path')
	parser.add_argument('--random_seed', type=int, default=0,
						help='Random seed of numpy and pytorch')
	parser.add_argument('--load', type=int, default=0,
						help='Whether load model and continue to train')
	parser.add_argument('--train', type=int, default=1,
						help='To train the model or not.')
	parser.add_argument('--save_final_results', type=int, default=1,
						help='To save the final validation and test results or not.')
	parser.add_argument('--regenerate', type=int, default=0,
						help='Whether to regenerate intermediate files')
	parser.add_argument('--versioned_cache', action='store_true',
						help='Keep reader pickles separate across Python, pandas and NumPy versions.')
	parser.add_argument('--dev_only', action='store_true',
						help='Read and evaluate train/dev splits only (BaseReader models).')
	parser.add_argument('--test_final_only', action='store_true',
						help='Load the test split after restoring the selected checkpoint.')
	return parser


def load_corpus(reader_args):
	cache_name = model_name.reader + reader_args.data_appendix
	if reader_args.dev_only:
		if model_name.reader != 'BaseReader':
			raise ValueError('Validation without test access requires a model that uses BaseReader')
		cache_name += '-dev-only'
	if reader_args.versioned_cache:
		cache_name += f'-py{sys.version_info.major}{sys.version_info.minor}-pd{pd.__version__}-np{np.__version__}'
	corpus_path = os.path.join(reader_args.path, reader_args.dataset, cache_name + '.pkl')
	if not reader_args.regenerate and os.path.exists(corpus_path):
		logging.info('Load corpus from {}'.format(corpus_path))
		with open(corpus_path, 'rb') as source:
			corpus = pickle.load(source)
	else:
		corpus = reader_name(reader_args)
		logging.info('Save corpus to {}'.format(corpus_path))
		with tempfile.NamedTemporaryFile(dir=os.path.dirname(corpus_path), delete=False) as temp:
			temp_path = temp.name
		try:
			with open(temp_path, 'wb') as dest:
				pickle.dump(corpus, dest)
			os.replace(temp_path, corpus_path)
		finally:
			if os.path.exists(temp_path):
				os.unlink(temp_path)
	if reader_args.dev_only and set(corpus.data_df) != {'train', 'dev'}:
		raise ValueError('Validation-only cache must contain exactly train and dev')
	return corpus


def main():
	logging.info('-' * 45 + ' BEGIN: ' + utils.get_time() + ' ' + '-' * 45)
	exclude = ['check_epoch', 'log_file', 'model_path', 'path', 'pin_memory', 'load',
			   'regenerate', 'sep', 'train', 'verbose', 'metric', 'test_epoch', 'buffer']
	logging.info(utils.format_arg_str(args, exclude_lst=exclude))

	# Random seed
	utils.init_seed(args.random_seed)

	# GPU
	os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
	args.device = torch.device('cpu')
	if args.gpu != '' and torch.cuda.is_available():
		args.device = torch.device('cuda')
	logging.info('Device: {}'.format(args.device))
	logging.info('Runtime: Python %s, PyTorch %s, pandas %s, NumPy %s',
				 sys.version.split()[0], torch.__version__, pd.__version__, np.__version__)
	if args.device.type == 'cuda':
		logging.info('GPU: %s (CUDA runtime %s)', torch.cuda.get_device_name(args.device), torch.version.cuda)

	if args.dev_only and args.test_final_only:
		raise ValueError('--dev_only and --test_final_only are mutually exclusive')
	reader_args = copy(args)
	reader_args.dev_only = args.dev_only or args.test_final_only
	if getattr(args, 'dev_selection', 'sampled') == 'full' and not reader_args.dev_only:
		raise ValueError('Full-catalogue checkpoint selection requires validation without test access')
	corpus = load_corpus(reader_args)
	phases = ['train', 'dev'] if reader_args.dev_only else ['train', 'dev', 'test']
	logging.info('Data splits: %s', ','.join(phases))

	# Define model
	model = model_name(args, corpus).to(args.device)
	logging.info('#params: {}'.format(model.count_variables()))
	logging.info(model)

	# Define dataset
	data_dict = dict()
	for phase in phases:
		data_dict[phase] = model_name.Dataset(model, corpus, phase)
		data_dict[phase].prepare()

	# Run model
	if reader_args.dev_only:
		args.test_epoch = -1
	runner = runner_name(args)
	if 'test' in data_dict:
		logging.info('Test Before Training: ' + runner.print_res(data_dict['test']))
	if args.load > 0:
		model.load_model()
	if args.train > 0:
		if args.device.type == 'cuda':
			torch.cuda.reset_peak_memory_stats(args.device)
		runner.train(data_dict)
		if args.device.type == 'cuda':
			peak_mib = torch.cuda.max_memory_allocated(args.device) / 2**20
			logging.info('Peak CUDA allocated during training and dev: %.1f MiB', peak_mib)

	# Evaluate final results
	eval_res = runner.print_res(data_dict['dev'])
	logging.info(os.linesep + 'Dev  After Training: ' + eval_res)
	if args.test_final_only:
		test_corpus = load_corpus(args)
		if (test_corpus.n_users, test_corpus.n_items) != (corpus.n_users, corpus.n_items):
			raise ValueError('The test split and the selected checkpoint use different user or item catalogues')
		data_dict['test'] = model_name.Dataset(model, test_corpus, 'test')
		data_dict['test'].prepare()
	if not args.dev_only:
		eval_res = runner.print_res(data_dict['test'])
		logging.info(os.linesep + 'Test After Training: ' + eval_res)
	if args.save_final_results==1: # save the prediction results
		save_rec_results(data_dict['dev'], runner, 100)
		if not args.dev_only:
			save_rec_results(data_dict['test'], runner, 100)
	model.actions_after_train()
	logging.info(os.linesep + '-' * 45 + ' END: ' + utils.get_time() + ' ' + '-' * 45)


def save_rec_results(dataset, runner, topk):
	model_name = '{0}{1}'.format(init_args.model_name,init_args.model_mode)
	result_path = os.path.join(runner.log_path,runner.save_appendix, 'rec-{}-{}.csv'.format(model_name,dataset.phase))
	utils.check_dir(result_path)

	if init_args.model_mode == 'CTR': # CTR task 
		logging.info('Saving CTR prediction results to: {}'.format(result_path))
		predictions, labels = runner.predict(dataset)
		users, items= list(), list()
		for i in range(len(dataset)):
			info = dataset[i]
			users.append(info['user_id'])
			items.append(info['item_id'][0])
		rec_df = pd.DataFrame(columns=['user_id', 'item_id', 'pCTR', 'label'])
		rec_df['user_id'] = users
		rec_df['item_id'] = items
		rec_df['pCTR'] = predictions
		rec_df['label'] = labels
		rec_df.to_csv(result_path, sep=args.sep, index=False)
	elif init_args.model_mode in ['TopK','']: # TopK Ranking task
		logging.info('Saving top-{} recommendation results to: {}'.format(topk, result_path))
		predictions = runner.predict(dataset)  # n_users, n_candidates
		users, rec_items, rec_predictions = list(), list(), list()
		for i in range(len(dataset)):
			info = dataset[i]
			users.append(info['user_id'])
			item_scores = zip(info['item_id'], predictions[i])
			sorted_lst = sorted(item_scores, key=lambda x: x[1], reverse=True)[:topk]
			rec_items.append([x[0] for x in sorted_lst])
			rec_predictions.append([x[1] for x in sorted_lst])
		rec_df = pd.DataFrame(columns=['user_id', 'rec_items', 'rec_predictions'])
		rec_df['user_id'] = users
		rec_df['rec_items'] = rec_items
		rec_df['rec_predictions'] = rec_predictions
		rec_df.to_csv(result_path, sep=args.sep, index=False)
	elif init_args.model_mode in ['Impression','General','Sequential']: # List-wise reranking task: Impression is reranking task for general/seq baseranker. General/Sequential is reranking task for rerankers with general/sequential input.
		logging.info('Saving all recommendation results to: {}'.format(result_path))
		predictions = runner.predict(dataset)  # n_users, n_candidates
		users, pos_items, pos_predictions, neg_items, neg_predictions= list(), list(), list(), list(), list()
		for i in range(len(dataset)):
			info = dataset[i]
			users.append(info['user_id'])
			pos_items.append(info['pos_items'])
			neg_items.append(info['neg_items'])
			pos_predictions.append(predictions[i][:dataset.pos_len])
			neg_predictions.append(predictions[i][:dataset.neg_len])
		rec_df = pd.DataFrame(columns=['user_id', 'pos_items', 'pos_predictions', 'neg_items', 'neg_predictions'])
		rec_df['user_id'] = users
		rec_df['pos_items'] = pos_items
		rec_df['pos_predictions'] = pos_predictions
		rec_df['neg_items'] = neg_items
		rec_df['neg_predictions'] = neg_predictions
		rec_df.to_csv(result_path, sep=args.sep, index=False)
	else:
		return 0
	logging.info("{} Prediction results saved!".format(dataset.phase))

if __name__ == '__main__':
	init_parser = argparse.ArgumentParser(description='Model')
	init_parser.add_argument('--model_name', type=str, default='SASRec', help='Choose a model to run.')
	init_parser.add_argument('--model_mode', type=str, default='', 
							 help='Model mode(i.e., suffix), for context-aware models to select "CTR" or "TopK" Ranking task;\
            						for general/seq models to select Normal (no suffix, model_mode="") or "Impression" setting;\
                  					for rerankers to select "General" or "Sequential" Baseranker.')
	init_args, init_extras = init_parser.parse_known_args()
	
	model_name = eval('{0}.{0}{1}'.format(init_args.model_name,init_args.model_mode))
	reader_name = eval('{0}.{0}'.format(model_name.reader))  # model chooses the reader
	runner_name = eval('{0}.{0}'.format(model_name.runner))  # model chooses the runner

	# Args
	parser = argparse.ArgumentParser(description='')
	parser = parse_global_args(parser)
	parser = reader_name.parse_data_args(parser)
	parser = runner_name.parse_runner_args(parser)
	parser = model_name.parse_model_args(parser)
	args, extras = parser.parse_known_args()
	
	args.data_appendix = '' # save different version of data for, e.g., context-aware readers with different groups of context
	if 'Context' in model_name.reader:
		args.data_appendix = '_context%d%d%d'%(args.include_item_features,args.include_user_features,
										args.include_situation_features)

	# Logging configuration
	log_args = [init_args.model_name+init_args.model_mode, args.dataset+args.data_appendix, str(args.random_seed)]
	for arg in ['lr', 'l2'] + model_name.extra_log_args:
		log_args.append(arg + '=' + str(eval('args.' + arg)))
	log_file_name = '__'.join(log_args).replace(' ', '__')
	if args.log_file == '':
		args.log_file = '../log/{}/{}.txt'.format(init_args.model_name+init_args.model_mode, log_file_name)
	if args.model_path == '':
		args.model_path = '../model/{}/{}.pt'.format(init_args.model_name+init_args.model_mode, log_file_name)

	utils.check_dir(args.log_file)
	logging.basicConfig(filename=args.log_file, level=args.verbose)
	logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
	logging.info(init_args)

	main()
