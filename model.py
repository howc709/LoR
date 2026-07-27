import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseResidualBlock(nn.Module):
    """
    A simplified NextItNet residual block without any task-specific masking.
    Each block follows the two-layer dilated convolution design from NextItNet
    and applies ReLU activations with a residual connection.
    """

    def __init__(self, in_channel, out_channel, kernel_size=3, dilation=1):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size

        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=(1, kernel_size), padding=0, dilation=dilation)
        self.ln1 = nn.LayerNorm(out_channel, eps=1e-8)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=(1, kernel_size), padding=0, dilation=dilation * 2)
        self.ln2 = nn.LayerNorm(out_channel, eps=1e-8)

    def forward(self, x):
        # First layer
        x_pad = self.conv_pad(x, self.dilation)
        out = self.conv1(x_pad).squeeze(2).permute(0, 2, 1)
        out = F.relu(self.ln1(out))

        # Second layer
        out_pad = self.conv_pad(out, self.dilation * 2)
        out = self.conv2(out_pad).squeeze(2).permute(0, 2, 1)
        out = F.relu(self.ln2(out))

        # Residual connection
        return out + x

    def conv_pad(self, x, dilation):
        inputs_pad = x.permute(0, 2, 1)  # [batch_size, embed_size, seq_len]
        inputs_pad = inputs_pad.unsqueeze(2)  # [batch_size, embed_size, 1, seq_len]
        pad = nn.ZeroPad2d(((self.kernel_size - 1) * dilation, 0, 0, 0))
        return pad(inputs_pad)




def _rms_tensor(x, clamp_min=None):
    x_detached = x.detach()
    if x_detached.numel() == 0:
        value = x_detached.new_tensor(0.0, dtype=torch.float32)
    else:
        value = torch.linalg.vector_norm(x_detached.float()) / (x_detached.numel() ** 0.5)
    if clamp_min is not None:
        value = value.clamp_min(clamp_min)
    return value


def _safe_logit(p):
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return float(np.log(p / (1.0 - p)))


def _apply_gate_strength(gate, gate_strength):
    strength = float(gate_strength)
    if strength == 1.0:
        return gate
    return 1.0 + strength * (gate - 1.0)


class InitialBoundaryHead(nn.Module):
    """Untied low-rank T1 boundary logit correction used by IBC."""

    def __init__(self, channels, logit_dim, rank=64, beta_max=0.5, beta_init=0.05):
        super().__init__()
        self.channels = int(channels)
        self.logit_dim = int(logit_dim)
        self.rank = max(1, int(rank))
        self.beta_max = float(beta_max)
        init_ratio = min(max(float(beta_init) / max(self.beta_max, 1e-8), 1e-6), 1.0 - 1e-6)
        self.raw_beta = nn.Parameter(torch.tensor(_safe_logit(init_ratio), dtype=torch.float32))
        self.norm = nn.LayerNorm(self.channels)
        self.down = nn.Linear(self.channels, self.rank)
        self.out = nn.Linear(self.rank, self.logit_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.down.weight, mean=0.0, std=self.channels ** -0.5)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def beta(self):
        return self.beta_max * torch.sigmoid(self.raw_beta)

    def forward(self, hidden, base_logits, detach_delta=False):
        delta_raw = self.out(F.gelu(self.down(self.norm(hidden))))
        base_rms = _rms_tensor(base_logits, clamp_min=1e-4)
        delta_rms = _rms_tensor(delta_raw, clamp_min=1e-4)
        delta_used = delta_raw * (base_rms / delta_rms).clamp(max=10.0)
        beta = self.beta()
        if detach_delta:
            delta_used = delta_used.detach()
            beta = beta.detach()
        return base_logits + beta * delta_used

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


class ResidualDeltaGatedBlock(nn.Module):
    """low-rank residual gate around a fixed NextItNet residual block."""

    def __init__(
        self,
        channels,
        kernel_size=3,
        dilation=1,
        gate_bias_init=4.0,
        gate_weight_zero_init=True,
        gate_dropout=0.0,
        task_condition='none',
        num_tasks=1,
        task_condition_lambda=1.0,
        task_delta='none',
        task_delta_rank=8,
        task_delta_lambda=1.0,
    ):
        super().__init__()
        self.channels = int(channels)
        self.fixed = BaseResidualBlock(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=(1, 1), padding=0)
        self.dropout = nn.Dropout(float(gate_dropout))

        self.task_condition = str(task_condition).lower()
        if self.task_condition not in ('none', 'bias', 'affine'):
            raise ValueError('unknown gate task_condition: ' + self.task_condition)
        self.task_condition_lambda = float(task_condition_lambda)

        self.task_delta = str(task_delta).lower()
        if self.task_delta not in ('none', 'diag', 'lowrank', 'full'):
            raise ValueError('unknown gate task_delta: ' + self.task_delta)
        self.task_delta_rank = max(1, int(task_delta_rank))
        self.task_delta_lambda = float(task_delta_lambda)

        n_tasks = max(1, int(num_tasks))
        self.task_gate_bias = nn.ParameterList()
        self.task_gate_scale = nn.ParameterList()
        self.task_gate_delta_diag = nn.ParameterList()
        self.task_gate_delta_left = nn.ParameterList()
        self.task_gate_delta_right = nn.ParameterList()
        self.task_gate_delta_full = nn.ModuleList()

        if self.task_condition in ('bias', 'affine'):
            self.task_gate_bias = nn.ParameterList([
                nn.Parameter(torch.zeros(self.channels)) for _ in range(n_tasks)
            ])
        if self.task_condition == 'affine':
            self.task_gate_scale = nn.ParameterList([
                nn.Parameter(torch.zeros(self.channels)) for _ in range(n_tasks)
            ])

        if self.task_delta == 'diag':
            self.task_gate_delta_diag = nn.ParameterList([
                nn.Parameter(torch.zeros(self.channels)) for _ in range(n_tasks)
            ])
        elif self.task_delta == 'lowrank':
            rank = min(self.task_delta_rank, self.channels)
            self.task_delta_rank = rank
            left = []
            right = []
            for _ in range(n_tasks):
                left_param = nn.Parameter(torch.empty(rank, self.channels))
                nn.init.normal_(left_param, mean=0.0, std=self.channels ** -0.5)
                right_param = nn.Parameter(torch.zeros(self.channels, rank))
                left.append(left_param)
                right.append(right_param)
            self.task_gate_delta_left = nn.ParameterList(left)
            self.task_gate_delta_right = nn.ParameterList(right)
        elif self.task_delta == 'full':
            for _ in range(n_tasks):
                module = nn.Conv2d(channels, channels, kernel_size=(1, 1), padding=0, bias=False)
                with torch.no_grad():
                    module.weight.zero_()
                self.task_gate_delta_full.append(module)

        self.reset_gate(float(gate_bias_init), bool(gate_weight_zero_init))

    def reset_gate(self, gate_bias_init, gate_weight_zero_init=True):
        with torch.no_grad():
            if gate_weight_zero_init:
                self.gate_conv.weight.zero_()
            if self.gate_conv.bias is not None:
                self.gate_conv.bias.fill_(gate_bias_init)

    def _condition_index(self, task_num):
        try:
            idx = int(task_num)
        except (TypeError, ValueError):
            idx = 0
        n_slots = max(
            len(self.task_gate_bias),
            len(self.task_gate_scale),
            len(self.task_gate_delta_diag),
            len(self.task_gate_delta_left),
            len(self.task_gate_delta_full),
        )
        return min(max(idx, 0), n_slots - 1) if n_slots > 0 else 0

    def apply_task_delta(self, x, gate_in, base_logit, task_num):
        if self.task_delta == 'none':
            return base_logit

        idx = self._condition_index(task_num)
        if self.task_delta == 'diag':
            delta = x * self.task_gate_delta_diag[idx].view(1, 1, self.channels)
        elif self.task_delta == 'lowrank':
            hidden = torch.matmul(x, self.task_gate_delta_left[idx].t())
            delta = torch.matmul(hidden, self.task_gate_delta_right[idx].t())
        else:
            delta = self.task_gate_delta_full[idx](gate_in).squeeze(2).permute(0, 2, 1)

        delta = self.task_delta_lambda * delta
        return base_logit + delta

    def apply_task_condition(self, logits, task_num):
        if self.task_condition == 'none':
            return logits

        idx = self._condition_index(task_num)
        bias = self.task_gate_bias[idx].view(1, 1, self.channels)
        if self.task_condition == 'bias':
            conditioned = logits + self.task_condition_lambda * bias
        else:
            scale = self.task_gate_scale[idx].view(1, 1, self.channels)
            conditioned = (1.0 + self.task_condition_lambda * scale) * logits + self.task_condition_lambda * bias

        return conditioned

    def forward(self, x, gate_strength=1.0, task_num=0):
        fixed_out = self.fixed(x)
        delta = fixed_out - x
        gate_in = x.permute(0, 2, 1).unsqueeze(2)
        base_logit = self.gate_conv(gate_in).squeeze(2).permute(0, 2, 1)
        precondition_logit = self.apply_task_delta(x, gate_in, base_logit, task_num)
        gate_logit = self.apply_task_condition(precondition_logit, task_num)
        gate = torch.sigmoid(gate_logit)
        gate = _apply_gate_strength(gate, gate_strength)
        gate = self.dropout(gate)
        gated_delta = gate * delta

        return x + gated_delta

    def base_gate_parameters(self):
        return list(self.gate_conv.parameters())

    def gate_condition_parameters(self):
        params = []
        for plist in (
            self.task_gate_bias,
            self.task_gate_scale,
            self.task_gate_delta_diag,
            self.task_gate_delta_left,
            self.task_gate_delta_right,
        ):
            params.extend(list(plist))
        for module in self.task_gate_delta_full:
            params.extend(list(module.parameters()))
        return params

    def gate_parameters(self):
        return self.base_gate_parameters() + self.gate_condition_parameters()

    def freeze_old_task_conditions(self, current_task):
        try:
            current_task = int(current_task)
        except (TypeError, ValueError):
            current_task = 0
        frozen = 0
        for plist in (
            self.task_gate_bias,
            self.task_gate_scale,
            self.task_gate_delta_diag,
            self.task_gate_delta_left,
            self.task_gate_delta_right,
        ):
            for idx, param in enumerate(plist):
                if idx < current_task:
                    param.requires_grad = False
                    frozen += param.numel()
        for idx, module in enumerate(self.task_gate_delta_full):
            if idx < current_task:
                for param in module.parameters():
                    param.requires_grad = False
                    frozen += param.numel()
        return frozen

class LoR(nn.Module):
    """Current mainline: low-rank residual gate plus optional IBC head."""

    def __init__(self, args):
        super().__init__()
        self.item_size = int(args.item_size)
        self.target_sizes = [int(x) for x in args.target_sizes]
        self.embedding_size = int(args.embedding_size)
        self.residual_channels = int(args.embedding_size)
        self.block_num = int(args.block_num)
        self.dilations = list(args.dilations) * self.block_num
        self.kernel_size = int(args.kernel_size)
        self.pad_token = int(args.pad_token)
        self.num_tasks = int(getattr(args, 'n_tasks', len(self.target_sizes)))

        self.gate_variant = str(getattr(args, 'gate_variant', 'residual_delta')).lower()
        if self.gate_variant != 'residual_delta':
            raise ValueError('only gate_variant=residual_delta is supported')
        self.gate_scope = str(getattr(args, 'gate_scope', 'top2')).lower()
        self.gate_dropout = float(getattr(args, 'gate_dropout', 0.0))
        self.gate_bias_init = float(getattr(args, 'gate_bias_init', 4.0))
        self.gate_weight_zero_init = int(getattr(args, 'gate_weight_zero_init', 1)) == 1
        self.gate_strength = float(getattr(args, 'gate_strength', 1.0))
        self.gate_task_strengths = self._parse_float_list(getattr(args, 'gate_task_strengths', ''))
        self.gate_task_condition = str(getattr(args, 'gate_task_condition', 'none')).lower()
        self.gate_task_condition_scope = str(getattr(args, 'gate_task_condition_scope', 'all')).lower()
        self.gate_task_condition_lambda = float(getattr(args, 'gate_task_condition_lambda', 1.0))
        self.gate_task_delta = str(getattr(args, 'gate_task_delta', 'none')).lower()
        self.gate_task_delta_scope = str(getattr(args, 'gate_task_delta_scope', 'first')).lower()
        self.gate_task_delta_rank = int(getattr(args, 'gate_task_delta_rank', 8))
        self.gate_task_delta_lambda = float(getattr(args, 'gate_task_delta_lambda', 1.0))

        self.ibc_enable = int(getattr(args, 'ibc_enable', 0)) == 1
        self.ibc_head_rank = int(getattr(args, 'ibc_head_rank', 64))
        self.ibc_beta_max = float(getattr(args, 'ibc_beta_max', 0.5))
        self.ibc_beta_init = float(getattr(args, 'ibc_beta_init', 0.05))

        self.embedding = nn.Embedding(self.item_size + 1, self.embedding_size, padding_idx=self.pad_token)
        stdv = np.sqrt(1.0 / (self.item_size + 1))
        self.embedding.weight.data.uniform_(-stdv, stdv)

        num_blocks = len(self.dilations)
        self.gated_block_indices = self._select_gated_block_indices(num_blocks, self.gate_scope)
        condition_indices = self._select_task_block_indices(self.gated_block_indices, self.gate_task_condition_scope)
        delta_indices = self._select_task_block_indices(self.gated_block_indices, self.gate_task_delta_scope)
        condition_set = set(condition_indices)
        delta_set = set(delta_indices)

        blocks = []
        for block_idx, dilation in enumerate(self.dilations):
            if block_idx in self.gated_block_indices:
                blocks.append(ResidualDeltaGatedBlock(
                    self.residual_channels,
                    kernel_size=self.kernel_size,
                    dilation=dilation,
                    gate_bias_init=self.gate_bias_init,
                    gate_weight_zero_init=self.gate_weight_zero_init,
                    gate_dropout=self.gate_dropout,
                    task_condition=(self.gate_task_condition if block_idx in condition_set else 'none'),
                    num_tasks=self.num_tasks,
                    task_condition_lambda=self.gate_task_condition_lambda,
                    task_delta=(self.gate_task_delta if block_idx in delta_set else 'none'),
                    task_delta_rank=self.gate_task_delta_rank,
                    task_delta_lambda=self.gate_task_delta_lambda,
                ))
            else:
                blocks.append(BaseResidualBlock(
                    self.residual_channels,
                    self.residual_channels,
                    kernel_size=self.kernel_size,
                    dilation=dilation,
                ))
        self.residual_blocks = nn.ModuleList(blocks)

        self.task_classifier = nn.ModuleList([
            nn.Linear(self.residual_channels, size + 1) for size in self.target_sizes
        ])
        for head in self.task_classifier:
            head.weight.data.normal_(0.0, 0.01)
            head.bias.data.fill_(0.1)

        self.ibc_boundary_head = None
        if self.ibc_enable:
            self.ibc_boundary_head = InitialBoundaryHead(
                self.residual_channels,
                self.target_sizes[0] + 1,
                rank=self.ibc_head_rank,
                beta_max=self.ibc_beta_max,
                beta_init=self.ibc_beta_init,
            )

        print('[LoR] variant={} scope={} gated_blocks={} task_condition={}/{} lambda={} task_delta={}/{} rank={} lambda={}'.format(
            self.gate_variant,
            self.gate_scope,
            self.gated_block_indices,
            self.gate_task_condition,
            self.gate_task_condition_scope,
            self.gate_task_condition_lambda,
            self.gate_task_delta,
            self.gate_task_delta_scope,
            self.gate_task_delta_rank,
            self.gate_task_delta_lambda,
        ))
        if self.ibc_enable:
            print('[LoR] IBC head_enable={} head_rank={} beta_max={} beta_init={}'.format(
                int(self.ibc_boundary_head is not None),
                self.ibc_head_rank,
                self.ibc_beta_max,
                self.ibc_beta_init,
            ))

    @staticmethod
    def _parse_float_list(value):
        tokens = [x.strip() for x in str(value or '').replace(',', ' ').split() if x.strip()]
        return [float(x) for x in tokens]

    @staticmethod
    def _parse_int_list(value):
        tokens = [x.strip() for x in str(value or '').replace(',', ' ').split() if x.strip()]
        return [int(x) for x in tokens]

    @staticmethod
    def _select_gated_block_indices(num_blocks, scope):
        scope = str(scope).lower()
        if scope in ('none', 'fixed'):
            return []
        if scope == 'last1':
            return [num_blocks - 1]
        if scope == 'block6':
            if num_blocks <= 6:
                raise ValueError('gate_scope=block6 requires at least 7 blocks')
            return [6]
        if scope == 'block7':
            if num_blocks <= 7:
                raise ValueError('gate_scope=block7 requires at least 8 blocks')
            return [7]
        if scope == 'all':
            return list(range(num_blocks))
        if scope == 'top2':
            return list(range(max(0, num_blocks - 2), num_blocks))
        if scope == 'top3':
            return list(range(max(0, num_blocks - 3), num_blocks))
        if scope == 'top4':
            return list(range(max(0, num_blocks - 4), num_blocks))
        raise ValueError('unknown gate_scope: ' + scope)

    @staticmethod
    def _select_task_block_indices(gated_indices, scope):
        gated_indices = list(gated_indices)
        scope = str(scope).lower()
        if not gated_indices or scope in ('none', 'off', 'fixed'):
            return []
        if scope == 'all':
            return gated_indices
        if scope in ('first', 'lower'):
            return [gated_indices[0]]
        if scope in ('last', 'upper'):
            return [gated_indices[-1]]
        if scope == 'block6':
            return [6] if 6 in gated_indices else []
        if scope == 'block7':
            return [7] if 7 in gated_indices else []
        if scope == 'top2':
            return gated_indices[-2:]
        raise ValueError('unknown task gate scope: ' + scope)

    def iter_gated_blocks(self):
        for block_idx, block in enumerate(self.residual_blocks):
            if hasattr(block, 'gate_parameters'):
                yield block_idx, block

    def gate_parameters(self):
        params = []
        for _, block in self.iter_gated_blocks():
            params.extend(block.gate_parameters())
        return params

    def base_gate_parameters(self):
        params = []
        for _, block in self.iter_gated_blocks():
            params.extend(block.base_gate_parameters())
        return params

    def gate_condition_parameters(self):
        params = []
        for _, block in self.iter_gated_blocks():
            params.extend(block.gate_condition_parameters())
        return params

    def freeze_old_task_gate_conditions(self, current_task):
        return sum(block.freeze_old_task_conditions(current_task) for _, block in self.iter_gated_blocks())

    def ibc_parameters(self):
        if not self.ibc_enable or self.ibc_boundary_head is None:
            return []
        return list(self.ibc_boundary_head.parameters())

    def freeze_ibc_modules(self):
        frozen = 0
        for param in self.ibc_parameters():
            param.requires_grad = False
            frozen += param.numel()
        return frozen

    def ibc_extra_num_params(self):
        return sum(p.numel() for p in self.ibc_parameters())

    def freeze_non_ibc_for_calibration(self):
        frozen = 0
        trainable = 0
        ibc_ids = {id(p) for p in self.ibc_parameters()}
        for param in self.parameters():
            if id(param) in ibc_ids:
                param.requires_grad = True
                trainable += param.numel()
            else:
                param.requires_grad = False
                frozen += param.numel()
        return frozen, trainable

    def gate_strength_for_task(self, task_num):
        try:
            task_idx = int(task_num)
        except (TypeError, ValueError):
            task_idx = 0
        if 0 <= task_idx < len(self.gate_task_strengths):
            return float(self.gate_task_strengths[task_idx])
        return self.gate_strength

    def _apply_ibc_boundary_head(self, hidden, base_logits, task_num):
        if self.ibc_boundary_head is None:
            return base_logits
        if int(task_num) != 0:
            return base_logits
        return self.ibc_boundary_head(hidden, base_logits)

    def _forward_backbone(self, x, task_num=0, capture_mid_block=None):
        out = self.embedding(x)
        gate_strength = self.gate_strength_for_task(task_num)
        h_capture = None
        for block_idx, block in enumerate(self.residual_blocks):
            if hasattr(block, 'gate_parameters'):
                out = block(out, gate_strength=gate_strength, task_num=task_num)
            else:
                out = block(out)
            if capture_mid_block is not None and block_idx == int(capture_mid_block):
                h_capture = out
        return out, h_capture

    def forward(self, x, task_num=0, onecall=False):
        task_num = int(task_num)
        out, _ = self._forward_backbone(x, task_num=task_num)
        if onecall:
            hidden = out[:, -1, :].view(-1, self.residual_channels)
        else:
            hidden = out.contiguous().view(-1, self.residual_channels)
        stable_logits = self.task_classifier[task_num](hidden)
        return self._apply_ibc_boundary_head(hidden, stable_logits, task_num)

    def forward_with_hidden(self, x, task_num=0, onecall=True, mid_block=None):
        task_num = int(task_num)
        out, h_mid = self._forward_backbone(x, task_num=task_num, capture_mid_block=mid_block)
        if onecall:
            h_final = out[:, -1, :].view(-1, self.residual_channels)
            if h_mid is not None:
                h_mid = h_mid[:, -1, :].view(-1, self.residual_channels)
        else:
            h_final = out.contiguous().view(-1, self.residual_channels)
            if h_mid is not None:
                h_mid = h_mid.contiguous().view(-1, self.residual_channels)
        stable_logits = self.task_classifier[task_num](h_final)
        stable_logits = self._apply_ibc_boundary_head(h_final, stable_logits, task_num)
        return stable_logits, h_final, h_mid
