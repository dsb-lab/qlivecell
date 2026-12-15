class CyclicList:
    def __init__(self, items):
        self.items = items
        if len(self.items) == 0:
            raise IndexError("CyclicList is empty")

    def __getitem__(self, index):
        normalized_index = index % len(self.items)
        return self.items[normalized_index]

    def __len__(self):
        return len(self.items)

    def get_control(self, item):
        return (item % len(self.items)) / (len(self) - 1)

    def get_map(self):
        item_list = []
        output_list = []
        for item in range(len(self)):
            item_list.append(self.get_control(item))
            output_list.append(self[item])
        return item_list, output_list
