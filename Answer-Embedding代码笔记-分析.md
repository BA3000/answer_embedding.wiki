## 实验准备

首先，说下训练前要配置好的环境

### 环境需求

1. easydict==1.9
2. nltk==3.4.0.3
3. h5py==2.9.0
4. python>3.0 （这个没什么疑问吧，2020年就停止维护Python 2了）
5. numpy>=1.10
6. pytorch==0.4 （用1.0版本的话需要改部分代码，否则会报错，因为我就是用1.0的，所以这个repo中的代码会尽量向PyTorch 1.0看齐）

### 数据预处理

#### 图片特征提取

原作者用的是[pytorch-resnet](https://github.com/Cyanogenoid/pytorch-resnet)的ResNet来进行特征提取的，这个repo做的就是将Caffe上的模型参数转换成了PyTorch能够调用的模型参数，从而达到在PyTorch上使用Caffe模型的目的（因为TorchVision提供的ResNet模型有点问题，所以尽量用这个）。预处理方法很简单，只需要git clone下[这个repo](https://github.com/Cyanogenoid/pytorch-vqa)，然后运行`preprocess-images.py`来直接提取就可以了，这个脚本会读取`config.py`中配置的图片路径，在提取之后会将所有的特征统一保存在`config.py`中配置的输出目录下。

原脚本第49行是`loader = create_coco_loader(config.train_path, config.val_path)`，即只提取`val`和`train`集合的图片的特征，如果需要提取`test`的的话就要改成`loader = create_coco_loader(config.train_path, config.val_path, config.test_path)`，记得`config.py`里面也要改下相应的路径配置。

跑完这个脚本之后就可以得到`resnet-14x14.h5`文件（可以在`config.py`中更改名字），改成`vqa-resnet-14x14.h5`之后放在本repo的`features`目录下(没这个目录就创建一个)。

#### 对问题和答案的预处理

这部分原作者在repo的介绍页上有些地方没有说清楚。首先要做的是将数据集下载到`data`目录中，作者已经写好下载的脚本了，可以直接`sh prepare_data.sh`来下载并对数据进行预处理。`prepare_data.sh`具体是做什么的可以直接看源代码，不难，总体来说就是干了下载并运行`data`目录下`preprocess_***.py`脚本而已。

但是这样子还不够，还需要跑到`tools`目录中运行`preprocess_answer.py`和`preprocess_question.py`来提取字典`vocab`才行，记得改`preprocess_answer.py`中的默认路径（或者在运行时用`python preprocess_answer.py --vocab_json_path`来覆盖默认值也行）和默认数据集（即改15和16行），可能也要改14行的`--max_answers`对应的值（默认是None，即直接对全部answers做处理，但是论文中用的是1000，对应VQA 1.0或3000， 对应VQA 2.0）。我比较懒，而且只打算在VQA数据集上跑，所以直接改了默认值，这样用的时候直接`python ***.py`就可以了，免得输错参数还得重新再来一次（而且在输入自定义的参数选项的时候按tab没有补全，懒癌发作遂如此）。

在运行了这两个脚本之后可以在`data`目录下看到生成的`answer.vocab.vqa.json`和`question.vocab.json`文件。

从这一步开始就可以很欢快地开始训练模型了。

## 训练模型

直接`python train_vqa_embedding.py`，即可，详细的参数设置看源码。