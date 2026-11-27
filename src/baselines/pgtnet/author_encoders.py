"""GraphGPS PE encoders with explicit configuration instead of global YACS.
See UPSTREAM_LICENSE.txt for the GraphGPS notice.
SignNet networks/PE forwards retain upstream calculations; registration and the
optional torch_scatter dependency are replaced with the existing PyG equivalent.
"""
from __future__ import annotations
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv
from torch_geometric.utils import scatter
from .author_config import randomWalkSteps

class SingletonBatchNorm1d(nn.BatchNorm1d):
    """Use running stats only for degenerate binary-prefix batches.

    Authors excluded length-one prefixes; this extension preserves our existing
    prefix eligibility without dropping observations or changing regular BN.
    """
    def forward(self, x):
        if self.training and x.numel() // x.size(1) <= 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)

def peNamespace(profile, name):
    values = {"layers": 3, "n_heads": 4, "post_layers": 0,
              "raw_norm_type": "none", "pass_as_var": False,
              **profile["configuration"]["posenc_" + name]}
    if name == "RWSE":
        values["kernel"] = {**values["kernel"], "times": randomWalkSteps(profile)}
    def ns(value):
        return SimpleNamespace(**{k: ns(v) for k, v in value.items()}) if isinstance(value, dict) else value
    return ns(values)


class MLP(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, use_bn=False, use_ln=False, dropout=0.5, activation='relu', residual=False):
        super().__init__()
        self.lins = nn.ModuleList()
        if use_bn:
            self.bns = nn.ModuleList()
        if use_ln:
            self.lns = nn.ModuleList()
        if num_layers == 1:
            self.lins.append(nn.Linear(in_channels, out_channels))
        else:
            self.lins.append(nn.Linear(in_channels, hidden_channels))
            if use_bn:
                self.bns.append(SingletonBatchNorm1d(hidden_channels))
            if use_ln:
                self.lns.append(nn.LayerNorm(hidden_channels))
            for layer in range(num_layers - 2):
                self.lins.append(nn.Linear(hidden_channels, hidden_channels))
                if use_bn:
                    self.bns.append(SingletonBatchNorm1d(hidden_channels))
                if use_ln:
                    self.lns.append(nn.LayerNorm(hidden_channels))
            self.lins.append(nn.Linear(hidden_channels, out_channels))
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise ValueError('Invalid activation')
        self.use_bn = use_bn
        self.use_ln = use_ln
        self.dropout = dropout
        self.residual = residual

    def forward(self, x):
        x_prev = x
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = self.activation(x)
            if self.use_bn:
                if x.ndim == 2:
                    x = self.bns[i](x)
                elif x.ndim == 3:
                    x = self.bns[i](x.transpose(2, 1)).transpose(2, 1)
                else:
                    raise ValueError('invalid dimension of x')
            if self.use_ln:
                x = self.lns[i](x)
            if self.residual and x_prev.shape == x.shape:
                x = x + x_prev
            x = F.dropout(x, p=self.dropout, training=self.training)
            x_prev = x
        x = self.lins[-1](x)
        if self.residual and x_prev.shape == x.shape:
            x = x + x_prev
        return x


class GIN(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels, n_layers, use_bn=True, dropout=0.5, activation='relu'):
        super().__init__()
        self.layers = nn.ModuleList()
        if use_bn:
            self.bns = nn.ModuleList()
        self.use_bn = use_bn
        update_net = MLP(in_channels, hidden_channels, hidden_channels, 2, use_bn=use_bn, dropout=dropout, activation=activation)
        self.layers.append(GINConv(update_net))
        for i in range(n_layers - 2):
            update_net = MLP(hidden_channels, hidden_channels, hidden_channels, 2, use_bn=use_bn, dropout=dropout, activation=activation)
            self.layers.append(GINConv(update_net))
            if use_bn:
                self.bns.append(SingletonBatchNorm1d(hidden_channels))
        update_net = MLP(hidden_channels, hidden_channels, out_channels, 2, use_bn=use_bn, dropout=dropout, activation=activation)
        self.layers.append(GINConv(update_net))
        if use_bn:
            self.bns.append(SingletonBatchNorm1d(hidden_channels))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            if i != 0:
                x = self.dropout(x)
                if self.use_bn:
                    if x.ndim == 2:
                        x = self.bns[i - 1](x)
                    elif x.ndim == 3:
                        x = self.bns[i - 1](x.transpose(2, 1)).transpose(2, 1)
                    else:
                        raise ValueError('invalid x dim')
            x = layer(x, edge_index)
        return x


class GINDeepSigns(nn.Module):
    """ Sign invariant neural network with MLP aggregation.
        f(v1, ..., vk) = rho(enc(v1) + enc(-v1), ..., enc(vk) + enc(-vk))
    """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, k, dim_pe, rho_num_layers, use_bn=False, use_ln=False, dropout=0.5, activation='relu'):
        super().__init__()
        self.enc = GIN(in_channels, hidden_channels, out_channels, num_layers, use_bn=use_bn, dropout=dropout, activation=activation)
        rho_dim = out_channels * k
        self.rho = MLP(rho_dim, hidden_channels, dim_pe, rho_num_layers, use_bn=use_bn, dropout=dropout, activation=activation)

    def forward(self, x, edge_index, batch_index):
        N = x.shape[0]
        x = x.transpose(0, 1)
        x = self.enc(x, edge_index) + self.enc(-x, edge_index)
        x = x.transpose(0, 1).reshape(N, -1)
        x = self.rho(x)
        return x


class MaskedGINDeepSigns(nn.Module):
    """ Sign invariant neural network with sum pooling and DeepSet.
        f(v1, ..., vk) = rho(enc(v1) + enc(-v1), ..., enc(vk) + enc(-vk))
    """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dim_pe, rho_num_layers, use_bn=False, use_ln=False, dropout=0.5, activation='relu'):
        super().__init__()
        self.enc = GIN(in_channels, hidden_channels, out_channels, num_layers, use_bn=use_bn, dropout=dropout, activation=activation)
        self.rho = MLP(out_channels, hidden_channels, dim_pe, rho_num_layers, use_bn=use_bn, dropout=dropout, activation=activation)

    def batched_n_nodes(self, batch_index):
        batch_size = batch_index.max().item() + 1
        one = batch_index.new_ones(batch_index.size(0))
        n_nodes = scatter(one, batch_index, dim=0, dim_size=batch_size, reduce='add')
        n_nodes = n_nodes.unsqueeze(1)
        return torch.cat([size * n_nodes.new_ones(size) for size in n_nodes])

    def forward(self, x, edge_index, batch_index):
        N = x.shape[0]
        K = x.shape[1]
        x = x.transpose(0, 1)
        x = self.enc(x, edge_index) + self.enc(-x, edge_index)
        x = x.transpose(0, 1)
        batched_num_nodes = self.batched_n_nodes(batch_index)
        mask = torch.cat([torch.arange(K).unsqueeze(0) for _ in range(N)])
        mask = (mask.to(batch_index.device) < batched_num_nodes.unsqueeze(1)).bool()
        x[~mask] = 0
        x = x.sum(dim=1)
        x = self.rho(x)
        return x


class SignNetNodeEncoder(torch.nn.Module):
    """SignNet Positional Embedding node encoder.
    https://arxiv.org/abs/2202.13013
    https://github.com/cptq/SignNet-BasisNet

    Uses precomputated Laplacian eigen-decomposition, but instead
    of eigen-vector sign flipping + DeepSet/Transformer, computes the PE as:
    SignNetPE(v_1, ... , v_k) = \rho ( [\\phi(v_i) + \rhi(−v_i)]^k_i=1 )
    where \\phi is GIN network applied to k first non-trivial eigenvectors, and
    \rho is an MLP if k is a constant, but if all eigenvectors are used then
    \rho is DeepSet with sum-pooling.

    SignNetPE of size dim_pe will get appended to each node feature vector.
    If `expand_x` set True, original node features will be first linearly
    projected to (dim_emb - dim_pe) size and the concatenated with SignNetPE.

    Args:
        dim_emb: Size of final node embedding
        expand_x: Expand node features `x` from dim_in to (dim_emb - dim_pe)
    """

    def __init__(self, dim_emb, expand_x=True, *, profile):
        super().__init__()
        dim_in = 1
        pecfg = peNamespace(profile, 'SignNet')
        dim_pe = pecfg.dim_pe
        model_type = pecfg.model
        if model_type not in ['MLP', 'DeepSet']:
            raise ValueError(f'Unexpected SignNet model {model_type}')
        self.model_type = model_type
        sign_inv_layers = pecfg.layers
        rho_layers = pecfg.post_layers
        if rho_layers < 1:
            raise ValueError(f'Num layers in rho model has to be positive.')
        max_freqs = pecfg.eigen.max_freqs
        self.pass_as_var = pecfg.pass_as_var
        if dim_emb - dim_pe < 1:
            raise ValueError(f'SignNet PE size {dim_pe} is too large for desired embedding size of {dim_emb}.')
        if expand_x:
            self.linear_x = nn.Linear(dim_in, dim_emb - dim_pe)
        self.expand_x = expand_x
        if self.model_type == 'MLP':
            self.sign_inv_net = GINDeepSigns(in_channels=1, hidden_channels=pecfg.phi_hidden_dim, out_channels=pecfg.phi_out_dim, num_layers=sign_inv_layers, k=max_freqs, dim_pe=dim_pe, rho_num_layers=rho_layers, use_bn=True, dropout=0.0, activation='relu')
        elif self.model_type == 'DeepSet':
            self.sign_inv_net = MaskedGINDeepSigns(in_channels=1, hidden_channels=pecfg.phi_hidden_dim, out_channels=pecfg.phi_out_dim, num_layers=sign_inv_layers, dim_pe=dim_pe, rho_num_layers=rho_layers, use_bn=True, dropout=0.0, activation='relu')
        else:
            raise ValueError(f'Unexpected model {self.model_type}')

    def forward(self, batch):
        if not (hasattr(batch, 'eigvals_sn') and hasattr(batch, 'eigvecs_sn')):
            raise ValueError(f"Precomputed eigen values and vectors are required for {self.__class__.__name__}; set config 'posenc_SignNet.enable' to True")
        eigvecs = batch.eigvecs_sn
        pos_enc = eigvecs.unsqueeze(-1)
        empty_mask = torch.isnan(pos_enc)
        pos_enc[empty_mask] = 0
        pos_enc = self.sign_inv_net(pos_enc, batch.edge_index, batch.batch)
        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x
        batch.x = torch.cat((h, pos_enc), 1)
        if self.pass_as_var:
            batch.pe_SignNet = pos_enc
        return batch


class LapPENodeEncoder(torch.nn.Module):
    """Laplace Positional Embedding node encoder.

    LapPE of size dim_pe will get appended to each node feature vector.
    If `expand_x` set True, original node features will be first linearly
    projected to (dim_emb - dim_pe) size and the concatenated with LapPE.

    Args:
        dim_emb: Size of final node embedding
        expand_x: Expand node features `x` from dim_in to (dim_emb - dim_pe)
    """

    def __init__(self, dim_emb, expand_x=True, *, profile):
        super().__init__()
        dim_in = 1
        pecfg = peNamespace(profile, 'LapPE')
        dim_pe = pecfg.dim_pe
        model_type = pecfg.model
        if model_type not in ['Transformer', 'DeepSet']:
            raise ValueError(f'Unexpected PE model {model_type}')
        self.model_type = model_type
        n_layers = pecfg.layers
        n_heads = pecfg.n_heads
        post_n_layers = pecfg.post_layers
        max_freqs = pecfg.eigen.max_freqs
        norm_type = pecfg.raw_norm_type.lower()
        self.pass_as_var = pecfg.pass_as_var
        if dim_emb - dim_pe < 0:
            raise ValueError(f'LapPE size {dim_pe} is too large for desired embedding size of {dim_emb}.')
        if expand_x and dim_emb - dim_pe > 0:
            self.linear_x = nn.Linear(dim_in, dim_emb - dim_pe)
        self.expand_x = expand_x and dim_emb - dim_pe > 0
        self.linear_A = nn.Linear(2, dim_pe)
        if norm_type == 'batchnorm':
            self.raw_norm = SingletonBatchNorm1d(max_freqs)
        else:
            self.raw_norm = None
        activation = nn.ReLU
        if model_type == 'Transformer':
            encoder_layer = nn.TransformerEncoderLayer(d_model=dim_pe, nhead=n_heads, batch_first=True)
            self.pe_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        else:
            layers = []
            if n_layers == 1:
                layers.append(activation())
            else:
                self.linear_A = nn.Linear(2, 2 * dim_pe)
                layers.append(activation())
                for _ in range(n_layers - 2):
                    layers.append(nn.Linear(2 * dim_pe, 2 * dim_pe))
                    layers.append(activation())
                layers.append(nn.Linear(2 * dim_pe, dim_pe))
                layers.append(activation())
            self.pe_encoder = nn.Sequential(*layers)
        self.post_mlp = None
        if post_n_layers > 0:
            layers = []
            if post_n_layers == 1:
                layers.append(nn.Linear(dim_pe, dim_pe))
                layers.append(activation())
            else:
                layers.append(nn.Linear(dim_pe, 2 * dim_pe))
                layers.append(activation())
                for _ in range(post_n_layers - 2):
                    layers.append(nn.Linear(2 * dim_pe, 2 * dim_pe))
                    layers.append(activation())
                layers.append(nn.Linear(2 * dim_pe, dim_pe))
                layers.append(activation())
            self.post_mlp = nn.Sequential(*layers)

    def forward(self, batch):
        if not (hasattr(batch, 'EigVals') and hasattr(batch, 'EigVecs')):
            raise ValueError(f"Precomputed eigen values and vectors are required for {self.__class__.__name__}; set config 'posenc_LapPE.enable' to True")
        EigVals = batch.EigVals
        EigVecs = batch.EigVecs
        if self.training:
            sign_flip = torch.rand(EigVecs.size(1), device=EigVecs.device)
            sign_flip[sign_flip >= 0.5] = 1.0
            sign_flip[sign_flip < 0.5] = -1.0
            EigVecs = EigVecs * sign_flip.unsqueeze(0)
        pos_enc = torch.cat((EigVecs.unsqueeze(2), EigVals), dim=2)
        empty_mask = torch.isnan(pos_enc)
        pos_enc[empty_mask] = 0
        if self.raw_norm:
            pos_enc = self.raw_norm(pos_enc)
        pos_enc = self.linear_A(pos_enc)
        if self.model_type == 'Transformer':
            pos_enc = self.pe_encoder(src=pos_enc, src_key_padding_mask=empty_mask[:, :, 0])
        else:
            pos_enc = self.pe_encoder(pos_enc)
        pos_enc = pos_enc.clone().masked_fill_(empty_mask[:, :, 0].unsqueeze(2), 0.0)
        pos_enc = torch.sum(pos_enc, 1, keepdim=False)
        if self.post_mlp is not None:
            pos_enc = self.post_mlp(pos_enc)
        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x
        batch.x = torch.cat((h, pos_enc), 1)
        if self.pass_as_var:
            batch.pe_LapPE = pos_enc
        return batch


class KernelPENodeEncoder(torch.nn.Module):
    """Configurable kernel-based Positional Encoding node encoder.

    The choice of which kernel-based statistics to use is configurable through
    setting of `kernel_type`. Based on this, the appropriate config is selected,
    and also the appropriate variable with precomputed kernel stats is then
    selected from PyG Data graphs in `forward` function.
    E.g., supported are 'RWSE', 'HKdiagSE', 'ElstaticSE'.

    PE of size `dim_pe` will get appended to each node feature vector.
    If `expand_x` set True, original node features will be first linearly
    projected to (dim_emb - dim_pe) size and the concatenated with PE.

    Args:
        dim_emb: Size of final node embedding
        expand_x: Expand node features `x` from dim_in to (dim_emb - dim_pe)
    """
    kernel_type = None

    def __init__(self, dim_emb, expand_x=True, *, profile):
        super().__init__()
        if self.kernel_type is None:
            raise ValueError(f"{self.__class__.__name__} has to be preconfigured by setting 'kernel_type' classvariable before calling the constructor.")
        dim_in = 1
        pecfg = peNamespace(profile, self.kernel_type)
        dim_pe = pecfg.dim_pe
        num_rw_steps = len(pecfg.kernel.times)
        model_type = pecfg.model.lower()
        n_layers = pecfg.layers
        norm_type = pecfg.raw_norm_type.lower()
        self.pass_as_var = pecfg.pass_as_var
        if dim_emb - dim_pe < 0:
            raise ValueError(f'PE dim size {dim_pe} is too large for desired embedding size of {dim_emb}.')
        if expand_x and dim_emb - dim_pe > 0:
            self.linear_x = nn.Linear(dim_in, dim_emb - dim_pe)
        self.expand_x = expand_x and dim_emb - dim_pe > 0
        if norm_type == 'batchnorm':
            self.raw_norm = SingletonBatchNorm1d(num_rw_steps)
        else:
            self.raw_norm = None
        activation = nn.ReLU
        if model_type == 'mlp':
            layers = []
            if n_layers == 1:
                layers.append(nn.Linear(num_rw_steps, dim_pe))
                layers.append(activation())
            else:
                layers.append(nn.Linear(num_rw_steps, 2 * dim_pe))
                layers.append(activation())
                for _ in range(n_layers - 2):
                    layers.append(nn.Linear(2 * dim_pe, 2 * dim_pe))
                    layers.append(activation())
                layers.append(nn.Linear(2 * dim_pe, dim_pe))
                layers.append(activation())
            self.pe_encoder = nn.Sequential(*layers)
        elif model_type == 'linear':
            self.pe_encoder = nn.Linear(num_rw_steps, dim_pe)
        else:
            raise ValueError(f"{self.__class__.__name__}: Does not support '{model_type}' encoder model.")

    def forward(self, batch):
        pestat_var = f'pestat_{self.kernel_type}'
        if not hasattr(batch, pestat_var):
            raise ValueError(f"Precomputed '{pestat_var}' variable is required for {self.__class__.__name__}; set config 'posenc_{self.kernel_type}.enable' to True, and also set 'posenc.kernel.times' values")
        pos_enc = getattr(batch, pestat_var)
        if self.raw_norm:
            pos_enc = self.raw_norm(pos_enc)
        pos_enc = self.pe_encoder(pos_enc)
        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x
        batch.x = torch.cat((h, pos_enc), 1)
        if self.pass_as_var:
            setattr(batch, f'pe_{self.kernel_type}', pos_enc)
        return batch


class RWSENodeEncoder(KernelPENodeEncoder):
    """Random Walk Structural Encoding node encoder.
    """
    kernel_type = 'RWSE'


def add_graph_token(data, token):
    """Helper function to augment a batch of PyG graphs
    with a graph token each. Note that the token is
    automatically replicated to fit the batch.

    Args:
        data: A PyG data object holding a single graph
        token: A tensor containing the graph token values

    Returns:
        The augmented data object.
    """
    B = len(data.batch.unique())
    tokens = torch.repeat_interleave(token, B, 0)
    data.x = torch.cat([tokens, data.x], 0)
    data.batch = torch.cat([torch.arange(0, B, device=data.x.device, dtype=torch.long), data.batch])
    data.batch, sort_idx = torch.sort(data.batch)
    data.x = data.x[sort_idx]
    return data


class NodeEncoder(torch.nn.Module):

    def __init__(self, embed_dim, num_in_degree, num_out_degree, input_dropout=0.0, use_graph_token: bool=True):
        """Implementation of the node encoder of Graphormer.
        This encoder is based on the implementation at:
        https://github.com/microsoft/Graphormer/tree/v1.0
        Note that this refers to v1 of Graphormer.

        Args:
            embed_dim: The number of hidden dimensions of the model
            num_in_degree: Maximum size of in-degree to encode
            num_out_degree: Maximum size of out-degree to encode
            input_dropout: Dropout applied to the input features
            use_graph_token: If True, adds the graph token to the incoming batch.
        """
        super().__init__()
        self.in_degree_encoder = torch.nn.Embedding(num_in_degree, embed_dim)
        self.out_degree_encoder = torch.nn.Embedding(num_out_degree, embed_dim)
        self.use_graph_token = use_graph_token
        if self.use_graph_token:
            self.graph_token = torch.nn.Parameter(torch.zeros(1, embed_dim))
        self.input_dropout = torch.nn.Dropout(input_dropout)
        self.reset_parameters()

    def forward(self, data):
        in_degree_encoding = self.in_degree_encoder(data.in_degrees)
        out_degree_encoding = self.out_degree_encoder(data.out_degrees)
        if data.x.size(1) > 0:
            data.x = data.x + in_degree_encoding + out_degree_encoding
        else:
            data.x = in_degree_encoding + out_degree_encoding
        if self.use_graph_token:
            data = add_graph_token(data, self.graph_token)
        data.x = self.input_dropout(data.x)
        return data

    def reset_parameters(self):
        self.in_degree_encoder.weight.data.normal_(std=0.02)
        self.out_degree_encoder.weight.data.normal_(std=0.02)
        if self.use_graph_token:
            self.graph_token.data.normal_(std=0.02)
