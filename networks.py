# L-infinity norm
# eps 0.039
# PGD attack
# 30 for Pong 72 for MsPacman
# 6 actions for Pong: 6*5 universal perturbations
# model is the actor network
# data is a collection of states which receives the same action output from the model


def uap(model, data, target_action, action_space, step_size= 0.006, eps = 0.039, success_rate= 1, batch_size = 64):
  perturbation = torch.zeros_like(data[0])

  attack_success = 0
  y_target = nn.functional.one_hot(torch.tensor(target_action), num_classes= action_space)

  cross_ent = nn.CrossEntropyLoss(reduction = 'none')

  batch_per_epoch = int(data.shape[0]/batch_size)

  # Continue until attack success is %100
  while(attack_success < success_rate):

    for i in tqdm(range(batch_per_epoch)):
      states = data[i*batch_size:(i+1)*batch_size]
      b_perturbation = perturbation.unsqueeze(0).repeat([batch_size, 1, 1, 1])
      b_target = y_target.repeat([batch_size,1])

      perturbed = torch.clamp((states + b_perturbation), 0, 1).requires_grad_(True)
      outputs = model(perturbed)

      loss =  torch.mean(cross_ent(outputs, b_target.float()))
      loss.backward()

      with torch.no_grad():
        grad_sign = perturbed.grad.data.mean(dim = 0).sign()
        perturbation = perturbation - grad_sign * step_size

        # L-infinity norm
        perturbation = torch.clamp(perturbation, -eps, eps)

    # evaluation
    #num_of_samples = 0
    attack_success = 0
    for i in tqdm(range(batch_per_epoch)):
      states = data[i*batch_size:(i+1)*batch_size]
      b_perturbation = perturbation.unsqueeze(0).repeat([batch_size, 1, 1, 1])
      perturbed = torch.clamp((states + b_perturbation), 0, 1)
      outputs = model(perturbed).detach()
      pred = torch.argmax(outputs, axis=1).numpy() # check if correct axis

      #num_of_samples += batch_size
      attack_success += np.sum(pred == target_action)

  return perturbation # detach ?


def query_uap(orig_action, lure_action):
  assert orig_action.shape[0] !=lure_action.shape[0]
  perturb = []
  for i in range(orig_action.shape[0]):
    key = '{}_{}'.format(orig_action[i].item(), lure_action[i].item()) # item ?
    perturb.append(uap_dict.get(key))

  return torch.as_tensor(perturb)

#query_uap(0,1)

# TODO: modeli loadlama
# TODO: her bir action icin state depolama
# TODO: collect samples 

# with the trained PPO model collect states with the same action output
# Let data be the
# for each other action call uap function to generate perturbations
# store them in a dict
#pert = uap(policy_net, transformed.repeat([64, 1, 1, 1]), 0, 6)

# Creation
list_of_keys = ['"{}_{}"'.format(i,j) for i in range(6) for j in range(6) if i != j]
dict_str = '{' + ':[], '.join(list_of_keys) + ':[]}'

uap_dict = json.loads(dict_str)
#print(uap_dict)

for i in range(action_space):
  for j in range(i, action_space):
    if (i!=j):
      key = '{}_{}'.format(i, j)
      uap_dict[key].append( uap(policy_net, transformed.repeat([64, 1, 1, 1]), j, action_space) ) # replace transformed array with correct states (action i)

      key = '{}_{}'.format(j, i)
      uap_dict[key].append( uap(policy_net, transformed.repeat([64, 1, 1, 1]), i, action_space) ) # replace transformed array with correct states (action j)

# we can dump the dictionary once trained the PPO and generate the perturbations
with open("uap.json", "w") as uap_file:
    json.dump(uap_dict, uap_file)


# read from file
'''with open('uap.json', 'r') as uap_file:

    uap_dict = json.load(uap_file)'''

