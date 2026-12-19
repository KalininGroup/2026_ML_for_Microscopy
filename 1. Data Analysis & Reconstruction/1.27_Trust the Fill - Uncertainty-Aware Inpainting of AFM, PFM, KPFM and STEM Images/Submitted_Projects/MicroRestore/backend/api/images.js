import {endpoint} from '../utils/response.js';
import {getImages,postImage,removeImage} from '../controllers/imageController.js';
export default endpoint({GET:getImages,POST:postImage,DELETE:removeImage});
