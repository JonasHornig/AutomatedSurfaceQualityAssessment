import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

import json
import math
import sys

from types import SimpleNamespace

from . import Logging as LOG

# The DINOv3 model code is loaded from GitHub through torch.hub. It is pinned to a fixed commit,
# so later changes to the DINOv3 repository can't change the extracted features.
DINOV3_HUB_REPOSITORY = "facebookresearch/dinov3:6876159a11b4df116f30f667f8c9888617df0751"

# Supported feature extractors. The name is used for the feature files <DataSet>_<Sample>_<Name>Features.h5 (it must not contain "_").
# The weights are gated and have to be downloaded from Meta into src/Models/.
DINOV3_MODELS = {
    # Name             : (torch.hub entry point, weights file)                                   # Parameters, feature dimension
    "DINOv3"           : ("dinov3_vitb16"    , "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"    ), #  86 M,  768
    "DINOv3-H16plus"   : ("dinov3_vith16plus", "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"), # 840 M, 1280
}

class DINOv1Model():
    def __init__(self):
        self.Preprocessor = transforms.Compose([
            transforms.ToTensor()                                                           ,
            transforms.Normalize(  mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) , ]) # normalizing images the same way the DINO training images were normalized
        self.Model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16', verbose=False)
        self.LoadModel()

    def LoadModel(self):
        assert isinstance(self.Model, nn.Module)
        self.Model.eval()

    def ApplyNetwork(self, Images, Log, ProgressBar=None, DetailedLog=False, MaxBatchSize: int = 64):
        """
        Expects data as python dictionary (Images)
        Images["Images"] - list of images
          Loaded in testing with PIL
        Images["Names"] - list of corresponding image names
          It is important that both lists have the same order
          From now on this will be assumed to be true
        
        Optional tqdm progress bar
        """
        
        #AUX.ConfirmEqualLength(Images["Images"], Images["Names"])
        
        BatchSize, NumberOfBatches = ComputeBatchSize(NumberOfImages=len(Images["Images"]), MaxBatchSize=MaxBatchSize)
        #LOG.ApplyDinoNetwork_FirstInstance(Log, MaxBatchSize, BatchSize, NumberOfBatches, DetailedLog, Images)

        ExtractedFeatures: list[torch.Tensor] = []
        for BatchIndex in range(NumberOfBatches):
            if DetailedLog:
                Log.W(f"        Batch Number {BatchIndex+1} out of {NumberOfBatches}")
                Log.W(f"        Index Name                           Dimension   Feature Vector")
            BatchedImages = Images["Images"][BatchIndex*BatchSize:(BatchIndex+1)*BatchSize]
            BatchedNames  = Images["Names" ][BatchIndex*BatchSize:(BatchIndex+1)*BatchSize]
            
            PreprocessedBatch = torch.stack([self.Preprocessor(Entry) for Entry in BatchedImages])
            with torch.no_grad():
                BatchFeatures = self.Model(PreprocessedBatch) # type: ignore  --  Shape: [BatchSize, 768]

            #LOG.ApplyDinoNetwork_SecondInstance(Log, DetailedLog, BatchedImages, BatchFeatures, BatchedNames)
            
            ExtractedFeatures.append(BatchFeatures)
            
            if ProgressBar:
                ProgressBar.update(len(BatchedImages))
        
        FeatureTensor = torch.cat(ExtractedFeatures, dim=0)  # Shape: [NumberOfImages, 768]
        Images["DinoFeatures"] = FeatureTensor

        #LOG.ApplyDinoNetwork_ThirdInstance(DetailedLog, Log, FeatureTensor, Images)

    def GetAttentionMap(self, Image: Image.Image):
        Device = next(self.Model.parameters()).device # type: ignore
        InputTensor = self.Preprocessor(Image).unsqueeze(0).to(Device) # type: ignore

        with torch.no_grad():
            AttentionMatrix = self.Model.get_last_selfattention(InputTensor) # type: ignore
            CLSAttention    = AttentionMatrix[0, :, 0, 1:].mean(dim=0).reshape(14, 14)
        return CLSAttention.cpu()
    
class DINOv3Model():
    def __init__(self, Name: str, ModelDirectory: str):
        if Name not in DINOV3_MODELS:
            raise ValueError(f"Unknown feature extractor {Name}. Available: {list(DINOV3_MODELS)}")
        self.HubEntryPoint, self.WeightsName = DINOV3_MODELS[Name]
        self.Preprocessor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(  mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) , ]) # normalizing images the same way the DINOv3 (LVD-1689M) training images were normalized
        # DINOv3 runs on an NVIDIA GPU if PyTorch was installed with CUDA, otherwise on the CPU. The features are returned on the CPU,
        # where the small embedding network runs (a GPU doesn't speed it up)
        self.Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.Model = torch.hub.load(DINOV3_HUB_REPOSITORY, self.HubEntryPoint, weights=f"{ModelDirectory}/{self.WeightsName}", verbose=False).to(self.Device) # type: ignore
        print(f"{Name} runs on the " + (f"GPU ({torch.cuda.get_device_name(self.Device)})" if self.Device.type == "cuda" else "CPU"), file=sys.stderr) # stderr keeps the JSON output of ClassifyImage clean

        assert isinstance(self.Model, nn.Module)
        self.Model.eval()

    def ApplyNetwork(self, Images, Log, ProgressBar=None, DetailedLog=False, MaxBatchSize: int = 64):
        """
        Extracts the DINOv3 features of one class and stores them as Images["DinoFeatures"] [Number of images, 768].
        Images["Images"] - list of PIL images
        Images["Names"]  - list of the corresponding image names, in the same order
        Optional tqdm progress bar
        """
        if not Images["Images"] or len(Images["Images"]) != len(Images["Names"]):
            raise ValueError(f"Expected the same, non-zero number of images and names, got {len(Images["Images"])} images and {len(Images["Names"])} names")

        BatchSize, NumberOfBatches = ComputeBatchSize(NumberOfImages=len(Images["Images"]), MaxBatchSize=MaxBatchSize)
        Log.W(f"Maximum Batch Size: {MaxBatchSize}, Calculated Batch Size: {BatchSize}, Resulting Number of Batches: {NumberOfBatches}")

        ExtractedFeatures: list[torch.Tensor] = []
        for BatchIndex in range(NumberOfBatches):
            BatchedImages = Images["Images"][BatchIndex*BatchSize:(BatchIndex+1)*BatchSize]
            BatchedNames  = Images["Names" ][BatchIndex*BatchSize:(BatchIndex+1)*BatchSize]

            PreprocessedBatch = torch.stack([self.Preprocessor(Entry) for Entry in BatchedImages])
            with torch.no_grad():
                BatchFeatures = self.Model(PreprocessedBatch.to(self.Device)).cpu() # type: ignore  --  Shape: [BatchSize, 768]

            if DetailedLog:
                LOG.FeatureBatch(Log, BatchIndex, NumberOfBatches, BatchedNames, BatchFeatures)
            ExtractedFeatures.append(BatchFeatures)

            if ProgressBar:
                ProgressBar.update(len(BatchedImages))

        Images["DinoFeatures"] = torch.cat(ExtractedFeatures, dim=0)  # Shape: [NumberOfImages, 768]

class ProtoNet():
    def __init__(self, Log, Controls, FeatureDimension: int):
        Log.W("\nCreating Proto Net\n====================")

        self.NumberOfHiddenLayers = Controls.NumberOfHiddenLayers
        self.FeatureDimension     = FeatureDimension
        self.EmbeddingDimension   = Controls.EmbeddingDimension
        self.Gamma                = Controls.Gamma

        self.Encoder = self.GetMlpEncoder(Log)
        for Line in str(self.Encoder).split("\n"):
            Log.W(f"{Line}")

        self.Prototypes = torch.Tensor()

    def GetMlpEncoder(self, Log):
        def MlpBlock(InputDimension, OutputDimension):
            return nn.Sequential(
                nn.Linear(InputDimension, OutputDimension) ,
                nn.BatchNorm1d(OutputDimension)            ,
                nn.LeakyReLU()                             )
    
        # The input layer is the DINOv3 feature vector itself. It is followed by NumberOfHiddenLayers hidden blocks (Linear, BatchNorm, LeakyReLU)
        # and a purely linear output layer projecting into the embedding space, so the embedding distances are not distorted by an activation.
        # Dimensions: Feature -> NumberOfHiddenLayers hidden widths -> Embedding
        NumberOfLayers = self.NumberOfHiddenLayers + 1
        Indices    = np.arange(0, NumberOfLayers+1, 1)
        Fraction   = (np.exp(-self.Gamma * Indices) - np.exp(-self.Gamma * NumberOfLayers)) / (1 - np.exp(-self.Gamma * NumberOfLayers))
        Dimensions = (self.EmbeddingDimension + (self.FeatureDimension-self.EmbeddingDimension)*Fraction).astype(int)

        MlpLayers = []
        for Index in range(self.NumberOfHiddenLayers):
            MlpLayers.append(MlpBlock(Dimensions[Index], Dimensions[Index+1]))
        MlpLayers.append(nn.Linear(Dimensions[-2], Dimensions[-1]))

        LOG.GenerateEncoder(Log, self.FeatureDimension, self.EmbeddingDimension, self.NumberOfHiddenLayers, self.Gamma, Indices, Dimensions)
        return nn.Sequential(*MlpLayers)
    
    def CalculateLoss(self, Episode):
        '''
        Loss J of one training episode, following Algorithm 1 from Snell et al. (2017).
        The prototype of each class is the mean embedding of its support samples. Each query sample is assigned the
        probability softmax(-d) over its squared Euclidean distances d to the prototypes, and the loss is the mean
        negative log probability of the correct class (= cross entropy with -d as logits).
        '''
        SupportTensor    = Episode["SupportTensor"]    # S_k, Dim: N_C, N_S, Feature dimension
        QueryTensor      = Episode["QueryTensor"]      # Q_k, Dim: N_C, N_Q, Feature dimension
        ValidationTensor = Episode["ValidationTensor"] # Held back validation images, Dim: Number of validation images, Feature dimension
        ValidationLabels = Episode["ValidationLabels"] # Episode label of each validation image
        NumberOfClasses, NumberOfSupportSamples, _ = SupportTensor.shape
        NumberOfQuerySamples                       = QueryTensor.size(1)

        # Support and query samples are embedded in one pass, so BatchNorm normalises them with the same batch statistics
        Embeddings        = self.Encoder(torch.cat([SupportTensor.flatten(0, 1), QueryTensor.flatten(0, 1)]))
        EpisodePrototypes = Embeddings[:NumberOfClasses * NumberOfSupportSamples].view(NumberOfClasses, NumberOfSupportSamples, -1).mean(1)
        QueryEmbeddings   = Embeddings[NumberOfClasses * NumberOfSupportSamples:]
        QueryLabels       = torch.arange(NumberOfClasses).repeat_interleave(NumberOfQuerySamples) # The query samples are ordered by class

        Distances = EuclideanDistance(QueryEmbeddings, EpisodePrototypes)
        Loss      = F.cross_entropy(-Distances, QueryLabels) # J
        Accuracy  = (Distances.argmin(1) == QueryLabels).float().mean()

        # Validation is done in evaluation mode (BatchNorm uses its running statistics) and without tracking gradients,
        # so that it neither influences the training nor depends on the composition of the batch.
        # The support samples are embedded again in evaluation mode, so that prototypes and validation samples are normalised the same way.
        self.Encoder.eval()
        with torch.no_grad():
            ValidationPrototypes = self.Encoder(SupportTensor.flatten(0, 1)).view(NumberOfClasses, NumberOfSupportSamples, -1).mean(1)
            ValidationOutput     = self.Encoder(ValidationTensor)
        self.Encoder.train()

        ValidationAccuracy = (EuclideanDistance(ValidationOutput, ValidationPrototypes).argmin(1) == ValidationLabels).float().mean()

        return Loss, {
            "Loss": Loss.item(),
            "Accuracy": Accuracy.item(),
            "ValidationAccuracy": ValidationAccuracy.item()}

    def ComputePrototypes(self, FeaturesPerClass: list[torch.Tensor]):
        '''
        Computes the final class prototypes after training as the mean embedding of the training images of each class.
        FeaturesPerClass is ordered by the label map, so prototype k belongs to the class with label k.
        The prototypes of the individual episodes can't be used for this, as their order follows the random class selection of the episode.
        '''
        WasTraining = self.Encoder.training
        self.Encoder.eval()
        with torch.no_grad():
            Prototypes = [self.Encoder(Features).mean(0) for Features in FeaturesPerClass]
        self.Encoder.train(WasTraining)
        self.Prototypes = torch.stack(Prototypes) # Dim: NumberOfClasses, EmbeddingDimension

    def Classify(self, Features) -> torch.Tensor:
        # Label (in label map order) of the closest final prototype for every feature vector
        WasTraining = self.Encoder.training
        self.Encoder.eval()
        with torch.no_grad():
            _, Classifications = EuclideanDistance(self.Encoder(Features), self.Prototypes).min(1)
        self.Encoder.train(WasTraining)
        return Classifications

    def SaveNetwork(self, OutputPath: str):
        # The prototypes are ordered by the label map, which is saved separately as Labelmap.json
        torch.save(self.Encoder.state_dict(), f"{OutputPath}/TrainedProtoNet.pth")
        torch.save(self.Prototypes, f"{OutputPath}/PrototypeEmbedding.pth")

    @staticmethod
    def LoadNetwork(Log, RunPath: str) -> tuple["ProtoNet", dict, dict]:
        '''
        Rebuilds a trained network from the output folder of a training run (Settings.json, TrainedProtoNet.pth, PrototypeEmbedding.pth, Labelmap.json).
        Returns the network in evaluation mode, the settings of the training run and the look up table {label : class name}.
        '''
        with open(f"{RunPath}/Settings.json") as SettingsFile:
            Settings = json.load(SettingsFile)
        with open(f"{RunPath}/Labelmap.json") as LabelMapFile:
            LookUpTable = {Label: Class for Class, Label in json.load(LabelMapFile).items()}
        Weights          = torch.load(f"{RunPath}/TrainedProtoNet.pth", weights_only=True)
        FeatureDimension = next(Tensor for Tensor in Weights.values() if Tensor.dim() == 2).shape[1] # input width of the first linear layer

        Network = ProtoNet(Log, SimpleNamespace(**Settings), FeatureDimension)
        Network.Encoder.load_state_dict(Weights)
        Network.Encoder.eval()
        Network.Prototypes = torch.load(f"{RunPath}/PrototypeEmbedding.pth", weights_only=True)
        return Network, Settings, LookUpTable

def ComputeBatchSize(NumberOfImages: int, MaxBatchSize: int) -> tuple[int, int]:
    NumberOfBatches = math.ceil(NumberOfImages / MaxBatchSize)
    EvenBatchSize   = math.ceil(NumberOfImages / NumberOfBatches)
    return int(EvenBatchSize), int(NumberOfBatches)

def EuclideanDistance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Squared Euclidean distance between every row of x [n, d] and every row of y [m, d], Dim: n, m
    # (Computed directly instead of with torch.cdist, whose square root has no gradient at a distance of zero)
    return (x[:, None, :] - y[None, :, :]).pow(2).sum(-1)